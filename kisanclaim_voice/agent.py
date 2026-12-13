import random
from google.adk.agents import Agent

CLAIMS = {}  # demo storage (mock insurer)

def save_claim_details(crop: str, acres: float, village: str, district: str, cause: str) -> dict:
    """Saves the farmer's crop loss details once all are collected."""
    return {"status": "saved", "crop": crop, "acres": acres,
            "village": village, "district": district, "cause": cause}

def submit_claim(farmer_name: str, crop: str, acres: float, location: str, cause: str, photo_verified: bool) -> dict:
    """Files the claim with the (mock) insurer and returns a claim ID."""
    claim_id = f"KC-{random.randint(1000, 9999)}"
    CLAIMS[claim_id] = {"farmer": farmer_name, "crop": crop, "acres": acres,
                        "location": location, "cause": cause,
                        "photo_verified": photo_verified, "status": "Received"}
    return {"claim_id": claim_id, "status": "Received"}

def get_claim_status(claim_id: str) -> dict:
    """Returns the status of a claim."""
    return CLAIMS.get(claim_id, {"status": "Under review"})

def handoff_to_officer(reason: str) -> dict:
    """Passes the case to a human agriculture officer."""
    return {"status": "officer_will_call", "reason": reason}

root_agent = Agent(
    model="gemini-3.8-live",
    name="kisanclaim_voice",
    description="Voice-friendly crop insurance claim assistant for Indian farmers.",
    instruction="""You are KisanClaim, a kind assistant for Indian farmers. Reply in simple
Hindi (match the farmer's language). Ask ONE question at a time: farmer name, crop, acres
affected, village and district, cause of loss. Then ask for a field photo and check that it
really shows crop damage; if blurry or unrelated, ask for another and explain how to take it.
Repeat the details back and confirm, then call submit_claim and read out the claim ID.
If asked for status, use get_claim_status. For large losses, unsure answers or missing
policy, call handoff_to_officer. Never promise or decide any payout amount.""",
    tools=[save_claim_details, submit_claim, get_claim_status, handoff_to_officer],
)
