output "public_ip" {
  description = "Elastic IP of the instance. Create a DNS A-record: <domain> -> this IP."
  value       = aws_eip.this.public_ip
}

output "instance_id" {
  description = "EC2 instance ID."
  value       = aws_instance.this.id
}

output "domain" {
  description = "Hostname Caddy serves."
  value       = var.domain
}

output "instance_type" {
  description = "Instance type backing the CPU decode workers."
  value       = var.instance_type
}

output "ssh_command" {
  description = "SSH into the instance."
  value       = "ssh -i ${var.project_name}-key.pem ubuntu@${aws_eip.this.public_ip}"
}

output "private_key_path" {
  description = "Local path to the generated SSH private key (also the value for the EC2_SSH_KEY GitHub secret)."
  value       = local_sensitive_file.private_key.filename
}

output "dns_record" {
  description = "DNS record to create before Let's Encrypt can issue a certificate."
  value       = "A  ${var.domain}  ->  ${aws_eip.this.public_ip}"
}

output "health_url" {
  description = "Liveness endpoint once DNS + HTTPS are live."
  value       = "https://${var.domain}/healthz"
}

output "demo_url" {
  description = "Browser demo page (mic streaming + file upload). Needs HTTPS for getUserMedia."
  value       = "https://${var.domain}/"
}

output "websocket_url" {
  description = "Live streaming endpoint. Send 16-bit PCM mono 16 kHz binary frames."
  value       = "wss://${var.domain}/ws/stream?model=english"
}

output "transcribe_url" {
  description = "Offline file transcription endpoint (multipart form field: file)."
  value       = "https://${var.domain}/transcribe?model=english"
}

output "metrics_url" {
  description = "Prometheus exposition."
  value       = "https://${var.domain}/metrics"
}

output "artifact_bucket" {
  description = "S3 bucket holding the application artifact pulled at boot."
  value       = aws_s3_bucket.artifacts.id
}

output "log_groups" {
  description = "CloudWatch log groups receiving bootstrap, app, and Caddy access logs."
  value = [
    aws_cloudwatch_log_group.bootstrap.name,
    aws_cloudwatch_log_group.app.name,
    aws_cloudwatch_log_group.caddy.name,
  ]
}
