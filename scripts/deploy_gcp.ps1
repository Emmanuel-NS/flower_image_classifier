# Deploy Flower Classifier API + UI to Google Cloud Run
# Prerequisites:
#   1. gcloud auth login
#   2. gcloud auth application-default login   (optional but useful)
#   3. Billing enabled on project static-booster-481615-v0
#
# Usage (PowerShell):
#   .\scripts\deploy_gcp.ps1

$ErrorActionPreference = "Stop"

$PROJECT = if ($env:GCP_PROJECT) { $env:GCP_PROJECT } else { "static-booster-481615-v0" }
$REGION = if ($env:GCP_REGION) { $env:GCP_REGION } else { "us-central1" }
$REPO = "flower-classifier"
$IMAGE = "$REGION-docker.pkg.dev/$PROJECT/$REPO/app:latest"

Write-Host "Project: $PROJECT"
Write-Host "Region:  $REGION"
Write-Host "Image:   $IMAGE"

gcloud config set project $PROJECT

Write-Host "Enabling required APIs..."
gcloud services enable `
  run.googleapis.com `
  cloudbuild.googleapis.com `
  artifactregistry.googleapis.com `
  --project $PROJECT

$repoExists = gcloud artifacts repositories describe $REPO --location=$REGION --project=$PROJECT 2>$null
if (-not $?) {
  Write-Host "Creating Artifact Registry repo..."
  gcloud artifacts repositories create $REPO `
    --repository-format=docker `
    --location=$REGION `
    --description="Flower classifier images" `
    --project=$PROJECT
}

Write-Host "Building image with Cloud Build (this can take 10-20 min)..."
gcloud builds submit `
  --tag $IMAGE `
  --project $PROJECT `
  --timeout=3600s

Write-Host "Deploying API..."
gcloud run deploy flower-api `
  --image $IMAGE `
  --region $REGION `
  --platform managed `
  --allow-unauthenticated `
  --port 8000 `
  --memory 4Gi `
  --cpu 2 `
  --timeout 300 `
  --max-instances 3 `
  --set-env-vars "SERVICE=api,TF_CPP_MIN_LOG_LEVEL=2" `
  --project $PROJECT

$API_URL = gcloud run services describe flower-api --region $REGION --project $PROJECT --format="value(status.url)"
Write-Host "API URL: $API_URL"

Write-Host "Deploying UI..."
gcloud run deploy flower-ui `
  --image $IMAGE `
  --region $REGION `
  --platform managed `
  --allow-unauthenticated `
  --port 8501 `
  --memory 2Gi `
  --cpu 1 `
  --timeout 300 `
  --max-instances 2 `
  --set-env-vars "SERVICE=ui,API_URL=$API_URL,TF_CPP_MIN_LOG_LEVEL=2" `
  --project $PROJECT

$UI_URL = gcloud run services describe flower-ui --region $REGION --project $PROJECT --format="value(status.url)"

Write-Host ""
Write-Host "===== DEPLOYED ====="
Write-Host "API:  $API_URL"
Write-Host "Docs: $API_URL/docs"
Write-Host "UI:   $UI_URL"
Write-Host "===================="
Write-Host "Paste these URLs into README.md"
