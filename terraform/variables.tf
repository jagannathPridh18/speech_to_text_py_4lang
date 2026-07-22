variable "region" {
  description = "AWS region to deploy into."
  type        = string
  default     = "ap-south-1" # Mumbai
}

variable "project_name" {
  description = "Short name used to tag and name resources."
  type        = string
  default     = "speech-to-text-4lang"
}

variable "instance_type" {
  description = <<-EOT
    EC2 instance type. Sizing rationale:

    scheduler.py runs ONE ModelWorker thread per loaded model, and each worker
    hands `S2T_NUM_THREADS` (default 2) threads to ONNX Runtime. Preloading all
    four languages therefore wants 4 workers x 2 threads = 8 busy vCPU at peak.
    sherpa-onnx streaming decode is purely CPU-bound (no GPU), and the four
    Zipformer2 encoders total only ~275 MB resident, so the box needs compute,
    not memory.

    c7i.2xlarge = 8 vCPU / 16 GiB maps exactly onto that thread budget. Per
    SERVING.md, 2 threads sustain ~95x real-time with 24 concurrent streams, so
    8 vCPU comfortably covers the default S2T_MAX_SESSIONS=64 cap.

    Downsize to c7i.xlarge (4 vCPU) if you preload only 1-2 languages.
  EOT
  type        = string
  default     = "c7i.2xlarge"
}

variable "root_volume_gb" {
  description = "Root EBS volume size in GB. The repo carries ~275 MB of .onnx model assets; the rest is OS + venv headroom."
  type        = number
  default     = 30
}

variable "domain" {
  description = "Public hostname Caddy serves with auto-HTTPS."
  type        = string
  default     = "speechtotext.chatbucket.chat"
}

variable "acme_email" {
  description = "Email used by Caddy/Let's Encrypt for ACME registration."
  type        = string
  default     = "udathak@gmail.com"
}

variable "repo_url" {
  description = "Source repository (reference only). The instance does NOT clone it: the repo is private and the deploy account lacks admin rights to register a deploy key, so code is shipped as an S3 artifact pulled with the instance IAM role instead."
  type        = string
  default     = "https://github.com/jagannathPridh18/speech_to_text_py_4lang.git"
}

variable "git_ref" {
  description = "Branch/tag the artifact was built from (recorded on the instance for traceability)."
  type        = string
  default     = "main"
}

variable "artifact_path" {
  description = "Local path to the application tarball uploaded to S3 and unpacked on the instance. Contains the app code plus the ~275 MB of .onnx model assets."
  type        = string
}

variable "ssh_allowed_cidr" {
  description = "CIDR allowed to reach SSH (port 22). Lock this down to your IP for production."
  type        = string
  default     = "0.0.0.0/0"
}

# ── Application tuning (S2T_* env vars consumed by server.py) ─────────

variable "s2t_preload" {
  description = "Comma-separated models loaded at startup. All four languages ship in the repo; unlisted ones still load lazily on first request."
  type        = string
  default     = "english,hindi,tamil,telugu"
}

variable "s2t_num_threads" {
  description = "ONNX Runtime threads per model worker."
  type        = number
  default     = 2
}

variable "s2t_max_sessions" {
  description = "Concurrent session cap; sessions beyond this are rejected (s2t_rejected_total)."
  type        = number
  default     = 64
}

variable "s2t_max_batch" {
  description = "Max streams packed into one batched decode call."
  type        = number
  default     = 16
}

variable "app_port" {
  description = "Port server.py binds on the loopback side of Caddy."
  type        = number
  default     = 8000
}

variable "use_spot" {
  description = <<-EOT
    Launch on Spot capacity instead of On-Demand.

    Needed today because ap-south-1 On-Demand Standard vCPU is exhausted
    (quota 16, 18 already in use), while the Spot bucket is a SEPARATE quota
    (L-34B43A08 = 32, only 2 used). Spot also runs ~64% cheaper.

    Paired with instance_interruption_behavior = "stop" and a persistent
    request, so an interrupted instance is stopped (EBS + Elastic IP + instance
    ID all preserved) and automatically restarted by AWS when capacity returns,
    rather than being terminated.

    Caveat: sessions are in-memory only, so an interruption drops in-flight
    WebSocket streams. Flip to false once the On-Demand quota increase lands.
  EOT
  type        = bool
  default     = true
}

variable "subnet_index" {
  description = "Index into the default VPC's subnets, i.e. which AZ to launch in. Spot placement score for this family is 3/10 across all Mumbai AZs, so a capacity failure may need a different index."
  type        = number
  default     = 0
}

variable "aws_max_retries" {
  description = "Provider retry budget. Kept low so an instance-capacity error fails fast instead of retrying for ~50 minutes."
  type        = number
  default     = 3
}
