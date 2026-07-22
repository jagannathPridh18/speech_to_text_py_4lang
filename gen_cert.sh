#!/usr/bin/env bash
# gen_cert.sh — generate a self-signed TLS cert/key for the demo server.
#
# Includes this machine's primary LAN IP as a Subject Alternative Name (SAN)
# so browsers on OTHER devices can accept the cert and — crucially — treat the
# page as a "secure context" so microphone capture (getUserMedia) is allowed.
#
# Usage:
#   ./gen_cert.sh
#   S2T_SSL_CERT=certs/cert.pem S2T_SSL_KEY=certs/key.pem ./.new_venv/bin/python server.py
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/certs"
mkdir -p "$DIR"

IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
IP="${IP:-127.0.0.1}"
SAN="DNS:localhost,IP:127.0.0.1"
[ "$IP" != "127.0.0.1" ] && SAN="$SAN,IP:$IP"

openssl req -x509 -newkey rsa:2048 -nodes -days 365 \
  -keyout "$DIR/key.pem" -out "$DIR/cert.pem" \
  -subj "/CN=s2t-demo" -addext "subjectAltName=$SAN"
chmod 600 "$DIR/key.pem"

echo
echo "Wrote:"
echo "  $DIR/cert.pem"
echo "  $DIR/key.pem"
echo "SAN: $SAN"
echo
echo "Start HTTPS server:"
echo "  S2T_SSL_CERT=$DIR/cert.pem S2T_SSL_KEY=$DIR/key.pem S2T_PORT=8443 ./.new_venv/bin/python server.py"
echo
echo "Then on another device open:  https://$IP:8443"
echo "(accept the self-signed warning once; mic will then be allowed)"
