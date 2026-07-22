# AWS Deployment

Production deployment of the 4-language streaming speech-to-text service
(English / Hindi / Tamil / Telugu) on AWS Mumbai (`ap-south-1`).

Nothing under this heading changes application behaviour — `server.py`,
`scheduler.py`, `streaming_recognize.py`, `config.py`, `main.py` and the
`app/` Android tree are untouched. All deployment concerns live in
`terraform/`, `deploy/` and `.github/workflows/`.

---

## Architecture

```
client (browser mic / WS client / curl)
        │  https + wss
        ▼
   Caddy :443            auto-HTTPS via Let's Encrypt, WebSocket upgrade,
        │                 flush_interval -1 so partial transcripts are not buffered
        ▼
  uvicorn :8000          server.py (FastAPI), bound to 127.0.0.1 only
        │
        ▼
  SchedulerHub           scheduler.py — one ModelWorker thread per model,
                         ~10 ms tick, batched decode_streams() across all
                         live + file sessions
        │
        ▼
  sherpa-onnx (CPU)      4 x Zipformer2 transducer, ~275 MB of .onnx assets
```

Single EC2 instance + Elastic IP. State is entirely in-memory (sessions), so
the box is disposable — rebuild by re-running Terraform.

## Sizing rationale

`scheduler.py` runs **one worker thread per loaded model**, and hands each
worker `S2T_NUM_THREADS` (default 2) ONNX Runtime threads. Preloading all four
languages is therefore a 4 x 2 = **8 vCPU** peak thread budget. The workload is
purely CPU-bound (no GPU path is used) and the four encoders total only
~275 MB resident — this needs compute, not memory.

`c7i.2xlarge` (8 vCPU / 16 GiB) maps exactly onto that budget. Per `SERVING.md`,
2 threads sustain ~95x real-time with 24 concurrent streams, so 8 vCPU
comfortably covers the default `S2T_MAX_SESSIONS=64` cap.

Preloading only 1–2 languages? Drop to `c7i.xlarge` and set `s2t_preload`
accordingly — unlisted models still load lazily on first request.

## What Terraform creates

| Resource | Notes |
|---|---|
| EC2 `c7i.2xlarge` + Elastic IP | Ubuntu 24.04, IMDSv2 required, encrypted gp3 root. On-Demand (see `use_spot`) |
| Security group | 80/443 world, 22 per `ssh_allowed_cidr` |
| S3 artifact bucket | Private, versioned, SSE-AES256; holds `app.tar.gz` |
| IAM role + profile | S3 artifact read, SSM Session Manager, CloudWatch agent |
| 3 CloudWatch log groups | `/bootstrap`, `/app`, `/caddy` — 30-day retention |
| 3 CloudWatch alarms | Status-check failed, CPU > 85%, disk > 85% |

## Deploy

```bash
# 1. Package the app (code + .onnx model assets)
tar --exclude='.git' --exclude='terraform/.terraform' \
    --exclude='terraform/*.tfstate*' --exclude='terraform/*.pem' \
    -czf /tmp/app.tar.gz .

# 2. Provision
cd terraform
terraform init
terraform apply -var="artifact_path=/tmp/app.tar.gz"
```

Then create the DNS A-record shown by `terraform output dns_record` and wait for
Caddy to obtain the certificate (it retries automatically once DNS resolves).

```bash
terraform output          # public_ip, health_url, websocket_url, ...
```

## CI/CD

| Workflow | Trigger | Does |
|---|---|---|
| `ci.yml` | every push / PR | ruff, byte-compile, **headless import check**, `terraform fmt/validate` |
| `deploy.yml` | push to `main`, manual | packages the tree, `scp`s it to the instance, reinstalls deps, restarts, health-checks, **auto-rolls-back** on failure |

Required repository secrets: `EC2_HOST`, `EC2_SSH_KEY` (optional `EC2_USER`).

The headless import check in CI guards a real failure mode: the serving path
must import with no audio device and no `sounddevice` installed.

---

## Three deviations from the usual pattern, and why

### 1. Dependencies come from `deploy/requirements-deploy.txt`, not `requirements.txt`

`requirements.txt` pins `sherpa-onnx>=1.123.10`. **That version does not exist.**
The highest published release is `1.13.4` on both PyPI and the k2-fsa wheel
index, and under PEP 440 `1.123.10 > 1.13.4` (123 > 13), so the constraint is
unsatisfiable and `pip install -r requirements.txt` fails outright.

`deploy/requirements-deploy.txt` pins `sherpa-onnx==1.13.4` and also drops
`sounddevice`, which is the microphone-capture path used only by `main.py` —
`server.py` and `scheduler.py` never import it (`scheduler.py:186` documents
this explicitly as "safe on a headless server"), so the server does not need
PortAudio.

**Recommended follow-up:** fix the pin in `requirements.txt` upstream. Until
then the deploy file is the source of truth for the running service.

### 2. On-Demand vs Spot capacity (`use_spot`, default `false`)

`ap-south-1` **On-Demand** Standard vCPU is tight: the quota is 16, and the
account was at 18 in use across other projects — over its own limit, so no
On-Demand instance of any size would launch. The service was initially brought
up on **Spot**, which is a *separate* quota bucket (`L-34B43A08` = 32) and
~64% cheaper ($0.129/hr vs $0.357/hr).

It now runs **On-Demand**: capacity was freed by stopping the idle
`visiting-card-scanner` (t3.2xlarge, 8 vCPU), taking usage from 18 back under
the quota. Spot was not acceptable long-term because sessions live entirely in
memory, so an interruption (5-10% for this family) drops every in-flight
WebSocket stream.

To fall back to Spot if On-Demand capacity disappears again, set
`use_spot = true`. Spot mode uses a persistent request with
`instance_interruption_behavior = "stop"`, so an interruption stops the box —
preserving EBS, the Elastic IP association and the instance ID — and AWS
restarts it when capacity returns.

**Toggling `use_spot` on an existing instance produces NO Terraform diff.** AWS
has no API to convert a running instance between Spot and On-Demand, and the
provider does not detect the change, so a plain `apply` silently leaves the
instance as-is. Force the replacement explicitly:

```bash
terraform apply -replace=aws_instance.this -var="use_spot=false"   -var="artifact_path=/tmp/app.tar.gz"
```

Spot placement score is 3/10 across all Mumbai AZs, so a Spot launch may
occasionally fail on capacity — retry with a different `subnet_index` (0/1/2).

### 3. The instance pulls code from S3, not from git

The source repo is **private**, and the deploy account has `push` but not
`admin` rights — so it cannot register a deploy key (`POST /repos/.../keys`
returns 404). Rather than place a personal access token on the box, Terraform
uploads the tree as an S3 object and the instance pulls it with its **IAM
role**. No GitHub credential ever lands on the instance.

`deploy.yml` follows the same principle in reverse: the GitHub runner is
already authenticated for the repo, so it packages and pushes the code over
SSH instead of the box pulling.

If someone with admin rights registers a read-only deploy key later, this can
be swapped back to a plain `git clone` — but the S3 path is arguably the better
production pattern anyway (immutable, versioned artifacts).

---

## Operations

```bash
ssh -i terraform/speech-to-text-4lang-key.pem ubuntu@<public_ip>

sudo systemctl status speech-to-text-4lang     # service state
tail -f /opt/speech-to-text-4lang/logs/app.log # application log
cat /opt/speech-to-text-4lang/ARTIFACT         # which revision is deployed
sudo tail -f /var/log/bootstrap.log            # first-boot provisioning
```

Endpoints (see `API.md` / `SERVING.md` for full detail):

```bash
curl https://speechtotext.chatbucket.chat/healthz
curl https://speechtotext.chatbucket.chat/models
curl https://speechtotext.chatbucket.chat/stats
curl -X POST "https://speechtotext.chatbucket.chat/transcribe?model=english" -F "file=@audio.wav"
# live: wss://speechtotext.chatbucket.chat/ws/stream?model=english
```

The browser demo at `/` needs HTTPS — `getUserMedia` only works in a secure
context, which is why Caddy/Let's Encrypt is mandatory rather than optional.

### Client note: `eof` does not produce a `final` on live streams

`scheduler.py` only runs `_finalize()` for `mode == "file"` sessions
(`scheduler.py:329-331`). A **live** WebSocket session that sends the text frame
`"eof"` therefore never receives a `final` or `eof` event — a client that blocks
waiting for one will hang. Live sessions get their `final` events from
**endpoint detection** instead (2.4 s silence, or 1.4 s after speech), which
works naturally for a real microphone because it keeps sending silence.

If you are feeding a live session from a *file*, append ~2 s of silence to
trigger the endpoint, or use `POST /transcribe`, which finalizes properly. The
bundled browser demo sidesteps this by sending `eof` and immediately closing
(`server.py:498`).

## Tuning

All exposed as Terraform variables, written to `/opt/<project>/app.env`:

| Var | Default | Meaning |
|---|---|---|
| `s2t_preload` | `english,hindi,tamil,telugu` | Models loaded at startup |
| `s2t_num_threads` | `2` | ONNX threads per model worker |
| `s2t_max_sessions` | `64` | Concurrent session cap |
| `s2t_max_batch` | `16` | Max streams per batched decode |

Watch `s2t_decode_batch_size` and `s2t_rejected_total` on `/metrics` — rising
rejections mean it is time to raise `s2t_max_sessions` or add a replica.
