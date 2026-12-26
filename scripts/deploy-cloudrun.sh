#!/usr/bin/env bash
# Deploy SmartASL to Google Cloud Run (L4 GPU, scales to zero when idle).
# Usage: GCP_PROJECT=my-project ./scripts/deploy-cloudrun.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PROJECT="${GCP_PROJECT:-$(gcloud config get-value project 2>/dev/null || true)}"
REGION="${GCP_REGION:-us-central1}"
SERVICE="${SERVICE_NAME:-smartasl}"

if [ -z "$PROJECT" ]; then
  echo "Set GCP_PROJECT=<your-gcp-project-id> (or run: gcloud config set project <id>)"
  exit 1
fi

# Call alerts are switched on once scripts/setup-call-alerts.sh has been run.
ALERTS=()
if gcloud secrets versions describe 1 --secret smartasl-vapid-private --project "$PROJECT" --quiet >/dev/null 2>&1; then
  ALERTS=(--update-secrets "VAPID_PRIVATE_KEY=smartasl-vapid-private:1" --update-env-vars "PUSH_STORE=firestore")
else
  echo "Note: lock-screen call alerts are off. Run ./scripts/setup-call-alerts.sh once to set them up."
fi

echo "Deploying $SERVICE to Cloud Run ($REGION, project=$PROJECT, L4 GPU, scale-to-zero)..."
gcloud run deploy "$SERVICE" \
  --quiet \
  --project "$PROJECT" \
  --region "$REGION" \
  --source "$ROOT" \
  --allow-unauthenticated \
  --port 8080 \
  --cpu 4 \
  --memory 16Gi \
  --gpu 1 \
  --gpu-type nvidia-l4 \
  --no-gpu-zonal-redundancy \
  --min-instances 0 \
  --max-instances 1 \
  --timeout 300 \
  ${ALERTS[@]+"${ALERTS[@]}"}

URL=$(gcloud run services describe "$SERVICE" --project "$PROJECT" --region "$REGION" --format='value(status.url)')
echo ""
echo "SmartASL is LIVE 24/7 (scales to zero when idle):"
echo "  iPhone / Android 1-tap install: $URL/install"
echo "  Web app:                        $URL/"
