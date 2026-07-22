#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────
# Bootstrap for the 4-language streaming speech-to-text service.
#
# Rendered by Terraform (templatefile): a doubled-dollar brace is passed
# through as a literal bash expansion; a single-dollar brace is a
# Terraform-injected value.
#
# Stack: sherpa-onnx (CPU) -> scheduler.py batching workers -> FastAPI
#        (server.py, uvicorn) -> Caddy (auto-HTTPS, WS passthrough).
# ─────────────────────────────────────────────────────────────────────
set -euxo pipefail
exec > >(tee -a /var/log/bootstrap.log) 2>&1
echo "=== bootstrap start $(date -u) ==="

export DEBIAN_FRONTEND=noninteractive

APP_DIR=/opt/${project_name}
REPO_DIR=$${APP_DIR}/repo
VENV_DIR=$${APP_DIR}/venv
LOGS_DIR=$${APP_DIR}/logs
ENV_FILE=$${APP_DIR}/app.env

mkdir -p "$${APP_DIR}" "$${LOGS_DIR}"

# ── 1. System packages ───────────────────────────────────────────────
# libsndfile1 is required by soundfile (decodes uploads for /transcribe).
# No PortAudio: server.py/scheduler.py never import sounddevice.
apt-get update -y
apt-get install -y --no-install-recommends \
  curl git ca-certificates gnupg unzip jq \
  python3 python3-venv python3-dev build-essential \
  libsndfile1

# ── 2. AWS CLI v2 (pulls the application artifact from S3) ───────────
curl -fsSL "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o /tmp/awscli.zip
unzip -q /tmp/awscli.zip -d /tmp
/tmp/aws/install --update
rm -rf /tmp/awscli.zip /tmp/aws

# ── 3. Fetch the application artifact ────────────────────────────────
# Not a git clone: the source repo is private and the deploy account cannot
# register a deploy key, so the code + .onnx models arrive as an S3 object
# read with this instance's IAM role. No GitHub credential on the box.
mkdir -p "$${REPO_DIR}"
aws s3 cp "s3://${artifact_bucket}/${artifact_key}" /tmp/app.tar.gz --region ${region}
tar -xzf /tmp/app.tar.gz -C "$${REPO_DIR}"
rm -f /tmp/app.tar.gz

# Record provenance for operators debugging a running box.
cat > "$${APP_DIR}/ARTIFACT" <<EOF
source_repo=${repo_url}
git_ref=${git_ref}
s3_uri=s3://${artifact_bucket}/${artifact_key}
deployed_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)
EOF

# ── 4. Python venv + deps ────────────────────────────────────────────
# Installs deploy/requirements-deploy.txt, NOT requirements.txt — the latter
# pins sherpa-onnx>=1.123.10, a version that does not exist (highest published
# is 1.13.4, and 1.123.10 sorts above it under PEP 440), so it cannot resolve.
# See the header of that file for the full rationale.
python3 -m venv "$${VENV_DIR}"
"$${VENV_DIR}/bin/pip" install --upgrade pip wheel setuptools
"$${VENV_DIR}/bin/pip" install -r "$${REPO_DIR}/deploy/requirements-deploy.txt"

# Self-host the Swagger UI assets so /docs works without a CDN round-trip.
( cd "$${REPO_DIR}" && ./fetch_docs_assets.sh ) || \
  echo "WARN: fetch_docs_assets.sh failed; /docs will fall back to the pinned CDN"

# ── 5. App environment ───────────────────────────────────────────────
cat > "$${ENV_FILE}" <<EOF
S2T_PROVIDER=cpu
S2T_NUM_THREADS=${s2t_num_threads}
S2T_MAX_SESSIONS=${s2t_max_sessions}
S2T_MAX_BATCH=${s2t_max_batch}
S2T_PRELOAD=${s2t_preload}
S2T_HOST=127.0.0.1
S2T_PORT=${app_port}
S2T_ASSETS_DIR=$${REPO_DIR}/app/src/main/assets
EOF
chmod 600 "$${ENV_FILE}"

chown -R ubuntu:ubuntu "$${APP_DIR}"

# ── 6. systemd service ───────────────────────────────────────────────
# Binds loopback only; Caddy owns 80/443 and terminates TLS.
cat > /etc/systemd/system/${project_name}.service <<EOF
[Unit]
Description=4-language streaming speech-to-text API (sherpa-onnx, CPU)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=ubuntu
WorkingDirectory=$${REPO_DIR}
EnvironmentFile=$${ENV_FILE}
ExecStart=$${VENV_DIR}/bin/python server.py
Restart=on-failure
RestartSec=10
# Preloading four Zipformer2 encoders takes a while on first boot.
TimeoutStartSec=0
StandardOutput=append:$${LOGS_DIR}/app.log
StandardError=append:$${LOGS_DIR}/app.log

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable ${project_name}.service
systemctl start ${project_name}.service

# ── 7. Caddy reverse proxy (auto-HTTPS) ──────────────────────────────
apt-get install -y debian-keyring debian-archive-keyring apt-transport-https
curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/gpg.key' \
  | gpg --dearmor -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt' \
  | tee /etc/apt/sources.list.d/caddy-stable.list
apt-get update -y
apt-get install -y caddy

# reverse_proxy forwards the WebSocket Upgrade for /ws/stream natively.
# `flush_interval -1` disables response buffering so partial transcript
# events reach the client immediately instead of being coalesced.
cat > /etc/caddy/Caddyfile <<EOF
{
    email ${acme_email}
}

${domain} {
    encode zstd gzip

    request_body {
        max_size 100MB
    }

    reverse_proxy 127.0.0.1:${app_port} {
        flush_interval -1
    }

    log {
        output file /var/log/caddy/access.log
        format json
    }
}
EOF

mkdir -p /var/log/caddy
chown -R caddy:caddy /var/log/caddy

systemctl enable caddy
systemctl restart caddy

# ── 8. CloudWatch agent (memory/disk metrics + log shipping) ─────────
curl -fsSL "https://amazoncloudwatch-agent-${region}.s3.${region}.amazonaws.com/ubuntu/amd64/latest/amazon-cloudwatch-agent.deb" \
  -o /tmp/cwagent.deb || \
  curl -fsSL "https://s3.amazonaws.com/amazoncloudwatch-agent/ubuntu/amd64/latest/amazon-cloudwatch-agent.deb" \
  -o /tmp/cwagent.deb
dpkg -i -E /tmp/cwagent.deb || true
rm -f /tmp/cwagent.deb

cat > /opt/aws/amazon-cloudwatch-agent/etc/cw-config.json <<EOF
{
  "agent": { "metrics_collection_interval": 60 },
  "metrics": {
    "namespace": "${project_name}",
    "append_dimensions": { "InstanceId": "\$${aws:InstanceId}" },
    "metrics_collected": {
      "mem": { "measurement": ["mem_used_percent"] },
      "disk": { "measurement": ["used_percent"], "resources": ["/"] }
    }
  },
  "logs": {
    "logs_collected": {
      "files": {
        "collect_list": [
          {
            "file_path": "/var/log/bootstrap.log",
            "log_group_name": "/${project_name}/bootstrap",
            "log_stream_name": "{instance_id}"
          },
          {
            "file_path": "$${LOGS_DIR}/app.log",
            "log_group_name": "/${project_name}/app",
            "log_stream_name": "{instance_id}"
          },
          {
            "file_path": "/var/log/caddy/access.log",
            "log_group_name": "/${project_name}/caddy",
            "log_stream_name": "{instance_id}"
          }
        ]
      }
    }
  }
}
EOF

/opt/aws/amazon-cloudwatch-agent/bin/amazon-cloudwatch-agent-ctl \
  -a fetch-config -m ec2 -s \
  -c file:/opt/aws/amazon-cloudwatch-agent/etc/cw-config.json || true

# ── 9. Wait for the app to become healthy ────────────────────────────
for i in $(seq 1 90); do
  if curl -fsS "http://127.0.0.1:${app_port}/healthz" >/dev/null 2>&1; then
    echo "app healthy after $${i} attempts"
    break
  fi
  echo "  ...waiting for models to preload ($${i})"
  sleep 10
done

echo "=== bootstrap finished $(date -u) ==="
