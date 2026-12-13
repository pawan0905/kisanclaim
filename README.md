# KisanClaim

Voice-first crop insurance claim assistant for Indian farmers, built for #BuildwithGemini.

## Parts
- `kisanclaim/` is the ADK agent, deployed to Agent Runtime and registered in Gemini Enterprise.
- `kisanclaim_voice/` is an ADK Live voice test agent.
- `app/` is the multilingual voice, video and photo web app (FastAPI and the Gemini Live API) on Cloud Run. It includes the weather check tool and a mock insurer.

## Run the web app
    cd app
    pip install -r requirements.txt
    export GOOGLE_CLOUD_PROJECT=your-project-id
    export GOOGLE_CLOUD_LOCATION=us-central1
    uvicorn main:app --port 8080

## Deploy
    gcloud run deploy kisanclaim --source . --region=us-central1 --allow-unauthenticated --max-instances=1 --timeout=3600

Needs a Google Cloud project with Vertex AI enabled. Claims are stored in memory, as a mock insurer for the demo. The bot never decides a payout.
