#!/usr/bin/env bash
# One-time setup for lock-screen call alerts on Google Cloud. Safe to run again.
# Usage: GCP_PROJECT=my-project ./scripts/setup-call-alerts.sh
#
# Creates, in your own Google Cloud project:
#   - a private alert key in Secret Manager (never shown or saved to this computer)
#   - a Firestore database, if the project has none, to remember which phones signed up
#   - permission for the SmartASL server to use those two things
# It does not deploy. Run scripts/deploy-cloudrun.sh afterwards.
set -euo pipefail
PROJECT="${GCP_PROJECT:-$(gcloud config get-value project 2>/dev/null || true)}"
REGION="${GCP_REGION:-us-central1}"
SERVICE="${SERVICE_NAME:-smartasl}"
SECRET="smartasl-vapid-private"

if [ -z "$PROJECT" ]; then
  echo "Set GCP_PROJECT=<your-gcp-project-id> (or run: gcloud config set project <id>)"
  exit 1
fi
echo "Setting up call alerts for $SERVICE ($REGION, project=$PROJECT)..."

# Keys typed directly into the service would block the Secret Manager one.
ENV_NAMES="$(gcloud run services describe "$SERVICE" --project "$PROJECT" --region "$REGION" --quiet \
  --format='json(spec.template.spec.containers[0].env)' 2>/dev/null || true)"
if printf '%s' "$ENV_NAMES" | tr -d ' \n' | grep -q '"name":"VAPID_PRIVATE_KEY","value":'; then
  echo "This service already has an alert key typed in by hand. Remove it, then run this script again:"
  echo "  gcloud run services update $SERVICE --project $PROJECT --region $REGION --remove-env-vars VAPID_PRIVATE_KEY,VAPID_PUBLIC_KEY"
  exit 1
fi

gcloud services enable secretmanager.googleapis.com firestore.googleapis.com --project "$PROJECT" --quiet

# 1. The alert key. An existing one is kept, because replacing it would cancel everyone's sign-up.
if ! gcloud secrets describe "$SECRET" --project "$PROJECT" --quiet >/dev/null 2>&1; then
  gcloud secrets create "$SECRET" --project "$PROJECT" --replication-policy automatic --quiet
fi
if ! gcloud secrets versions describe 1 --secret "$SECRET" --project "$PROJECT" --quiet >/dev/null 2>&1; then
  KEY="$(openssl ecparam -name prime256v1 -genkey -noout -outform DER | tail -c +8 | head -c 32 \
    | openssl base64 -A | tr '/+' '_-' | tr -d '=')"
  if [ "${#KEY}" -ne 43 ]; then
    echo "Could not generate an alert key with openssl. Nothing was stored."
    exit 1
  fi
  printf '%s' "$KEY" | gcloud secrets versions add "$SECRET" --project "$PROJECT" --data-file=- --quiet
  unset KEY
fi

# 2. The sign-up database. A project's database location can never be changed later.
DB_TYPE="$(gcloud firestore databases describe --database='(default)' --project "$PROJECT" --quiet \
  --format='value(type)' 2>/dev/null || true)"
if [ -z "$DB_TYPE" ]; then
  gcloud firestore databases create --database='(default)' --location "$REGION" \
    --type firestore-native --project "$PROJECT" --quiet
elif [ "$DB_TYPE" != "FIRESTORE_NATIVE" ]; then
  echo "This project's default database is of type $DB_TYPE, which SmartASL can't use for sign-ups."
  exit 1
fi

# 3. Let the server, and nothing else, use them.
ACCOUNT="$(gcloud run services describe "$SERVICE" --project "$PROJECT" --region "$REGION" --quiet \
  --format='value(spec.template.spec.serviceAccountName)' 2>/dev/null || true)"
if [ -z "$ACCOUNT" ]; then
  ACCOUNT="$(gcloud projects describe "$PROJECT" --format='value(projectNumber)')-compute@developer.gserviceaccount.com"
fi
gcloud secrets add-iam-policy-binding "$SECRET" --project "$PROJECT" --quiet \
  --member "serviceAccount:$ACCOUNT" --role roles/secretmanager.secretAccessor >/dev/null
gcloud projects add-iam-policy-binding "$PROJECT" --condition=None --quiet \
  --member "serviceAccount:$ACCOUNT" --role roles/datastore.user >/dev/null

echo ""
echo "Call alerts are set up. To switch them on, deploy:"
echo "  GCP_PROJECT=$PROJECT GCP_REGION=$REGION SERVICE_NAME=$SERVICE ./scripts/deploy-cloudrun.sh"
