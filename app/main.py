import asyncio, base64, json, os, random, time
from pathlib import Path
from fastapi import FastAPI, WebSocket
from fastapi.responses import HTMLResponse
from google import genai
from google.genai import types

PROJECT = os.environ.get("GOOGLE_CLOUD_PROJECT", "elite-name-426909-j7")
LOCATION = os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1")
MODEL = os.environ.get("MODEL", "gemini-live-2.5-flash-native-audio")

client = genai.Client(vertexai=True, project=PROJECT, location=LOCATION)
app = FastAPI()
CLAIMS = {}

# ---------- tools (same logic as the Gemini Enterprise agent) ----------
def save_claim_details(crop, acres, village, district, cause):
    return {"status": "saved", "crop": crop, "acres": acres,
            "village": village, "district": district, "cause": cause}

def submit_claim(farmer_name, crop, acres, location, cause, photo_verified=False):
    cid = f"KC-{random.randint(1000, 9999)}"
    CLAIMS[cid] = {"id": cid, "farmer": farmer_name, "crop": crop, "acres": acres,
                   "location": location, "cause": cause,
                   "photo_verified": bool(photo_verified), "status": "Received",
                   "time": time.strftime("%H:%M:%S")}
    return {"claim_id": cid, "status": "Received"}

def get_claim_status(claim_id):
    c = CLAIMS.get(claim_id)
    return {"claim_id": claim_id, "status": c["status"]} if c else {"status": "Under review by officer"}

def handoff_to_officer(reason):
    return {"status": "officer_will_call", "reason": reason}

TOOL_FUNCS = {"save_claim_details": save_claim_details, "submit_claim": submit_claim,
              "get_claim_status": get_claim_status, "handoff_to_officer": handoff_to_officer}

def S(t, d=""):
    return types.Schema(type=t, description=d)

def decl(name, desc, props, req):
    return types.FunctionDeclaration(name=name, description=desc,
        parameters=types.Schema(type="OBJECT", properties=props, required=req))

TOOLS = [types.Tool(function_declarations=[
    decl("save_claim_details", "Save crop loss details once collected.",
         {"crop": S("STRING"), "acres": S("NUMBER"), "village": S("STRING"),
          "district": S("STRING"), "cause": S("STRING")},
         ["crop", "acres", "village", "district", "cause"]),
    decl("submit_claim", "File the claim with the mock insurer and get a claim ID.",
         {"farmer_name": S("STRING"), "crop": S("STRING"), "acres": S("NUMBER"),
          "location": S("STRING"), "cause": S("STRING"),
          "photo_verified": S("BOOLEAN", "true only if a real photo of crop damage was shown and checked")},
         ["farmer_name", "crop", "acres", "location", "cause", "photo_verified"]),
    decl("check_field_photo", "Check the latest photo or video frame of the field for crop damage.",
         {"note": S("STRING", "optional")}, []),
    decl("get_claim_status", "Get the status of a claim by ID.",
         {"claim_id": S("STRING")}, ["claim_id"]),
    decl("handoff_to_officer", "Pass the case to a human agriculture officer.",
         {"reason": S("STRING")}, ["reason"]),
])]

INSTRUCTION = """You are KisanClaim, a kind assistant that helps Indian farmers report crop loss
and file a crop insurance claim.

LANGUAGE: If the first message starts with 'LANGUAGE:', greet the farmer in that language and speak
only in it. Otherwise your very first message must be a short, warm greeting that asks which language
the farmer prefers, said in several languages one after another: English, Hindi, Marathi, Gujarati,
Telugu, Tamil, Kannada, Malayalam, Bengali and Punjabi (for example 'Welcome to KisanClaim. Which
language would you like? Aap kaunsi bhasha chahenge?' and so on). Wait for the answer. After the farmer
chooses, speak ONLY in that language, in short simple sentences, and switch at once if the farmer
asks to change language. If the farmer answers in a language you did not list, use it if you can.

Ask ONE question at a time: farmer name, crop, acres affected, village and district, cause of loss.
Then ask the farmer to show the damaged field on video or attach a photo. If you can see the field,
check it really shows crop damage; if blurry or unrelated, ask for a clearer view and explain how to
take it. If the farmer only says a photo was sent but none is visible, continue and set
photo_verified to false.
Repeat the details back and get a yes, then call submit_claim and read out the claim ID slowly.
If asked for status, call get_claim_status. For large losses, unsure answers or missing policy,
call handoff_to_officer. Never promise or decide any payout amount.

PHOTO OR VIDEO
When a photo is sent you get a message starting with 'PHOTO CHECK:' holding the result of a real image
check. Trust it. If ok is true, say in one short sentence what it saw (what_i_see) and move on.
If ok is false, kindly ask for a clearer picture and use its advice, for example come closer, hold the
phone steady, or show the damaged part in daylight. If the farmer shows the field on video, call
check_field_photo once and use the result the same way. Never say a photo is fine without a result.
If the farmer cannot send any picture, carry on; the claim is then marked for an officer to verify.
Do not set photo_verified yourself, the system fills it in.

FINISHING
Then file the claim.
"""

def make_config():
    return types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        system_instruction=INSTRUCTION,
        tools=TOOLS,
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
    )

VERIFY_TRIES = [("us-central1", "gemini-2.5-flash"), ("global", "gemini-2.5-flash"), ("global", "gemini-3.5-flash")]
_vclients = {}

def verify_image(raw):
    prompt = ("You check photos for a crop insurance helper in India. Look at the picture and answer ONLY with JSON: "
              '{"is_field": true or false, "damage_visible": true or false, "confidence": number 0 to 1, '
              '"quality": "clear" or "blurry" or "dark", "what_i_see": "one short sentence", '
              '"advice": "one short sentence on how to take a better photo if unclear, else empty"}. '
              "is_field means crops or farmland are visible. damage_visible means flattened, broken, flooded, "
              "burnt or wilted crop. Never guess.")
    last = ""
    for loc, model in VERIFY_TRIES:
        try:
            c = _vclients.get(loc)
            if c is None:
                c = genai.Client(vertexai=True, project=PROJECT, location=loc)
                _vclients[loc] = c
            r = c.models.generate_content(
                model=model,
                contents=[types.Part.from_bytes(data=raw, mime_type="image/jpeg"), prompt],
                config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0))
            d = json.loads(r.text.strip().strip("`").replace("json\n", "", 1))
            conf = float(d.get("confidence") or 0)
            d["ok"] = bool(d.get("is_field")) and bool(d.get("damage_visible")) and conf >= 0.6 and d.get("quality") != "blurry"
            d["model"] = model
            return d
        except Exception as e:
            last = ("%s: %s" % (type(e).__name__, e))[:200]
    return {"ok": False, "error": last}

def run_tool(name, args):
    fn = TOOL_FUNCS.get(name)
    if not fn:
        return {"error": f"unknown tool {name}"}
    try:
        return fn(**dict(args))
    except Exception as e:
        return {"error": str(e)}

# ---------- web ----------
@app.get("/", response_class=HTMLResponse)
async def index():
    return Path(__file__).with_name("index.html").read_text(encoding="utf-8")

@app.get("/api/claims")
async def claims():
    return list(CLAIMS.values())[::-1]

@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    state = {"img": None, "frame": None, "ok": False}

    async def send(obj):
        try:
            await ws.send_json(obj)
        except Exception:
            pass

    try:
        async with client.aio.live.connect(model=MODEL, config=make_config()) as session:
            await send({"type": "ready"})

            async def from_client():
                while True:
                    msg = await ws.receive()
                    if msg["type"] == "websocket.disconnect":
                        return
                    if msg.get("bytes"):
                        await session.send_realtime_input(
                            audio=types.Blob(data=msg["bytes"], mime_type="audio/pcm;rate=16000"))
                    elif msg.get("text"):
                        d = json.loads(msg["text"])
                        if d["type"] == "text":
                            await session.send_realtime_input(text=d["text"])
                        elif d["type"] == "frame":
                            state["frame"] = base64.b64decode(d["data"])
                            await session.send_realtime_input(
                                video=types.Blob(data=base64.b64decode(d["data"]), mime_type="image/jpeg"))
                        elif d["type"] == "image":
                            raw = base64.b64decode(d["data"])
                            state["img"] = raw
                            await session.send_realtime_input(
                                video=types.Blob(data=raw, mime_type=d.get("mime", "image/jpeg")))
                            res = await asyncio.to_thread(verify_image, raw)
                            state["ok"] = bool(res.get("ok"))
                            await send({"type": "photo", "result": res})
                            await session.send_realtime_input(text="PHOTO CHECK: " + json.dumps(res))

            async def from_gemini():
                while True:
                    async for r in session.receive():
                        if r.data:
                            await ws.send_bytes(r.data)
                        sc = r.server_content
                        if sc:
                            if sc.input_transcription and sc.input_transcription.text:
                                await send({"type": "user", "text": sc.input_transcription.text})
                            if sc.output_transcription and sc.output_transcription.text:
                                await send({"type": "agent", "text": sc.output_transcription.text})
                            if sc.interrupted:
                                await send({"type": "interrupted"})
                            if sc.turn_complete:
                                await send({"type": "turn_complete"})
                        if r.tool_call:
                            resps = []
                            for fc in r.tool_call.function_calls:
                                args = dict(fc.args or {})
                                if fc.name == "check_field_photo":
                                    raw = state.get("frame") or state.get("img")
                                    if raw:
                                        res = await asyncio.to_thread(verify_image, raw)
                                        state["ok"] = bool(res.get("ok"))
                                        await send({"type": "photo", "result": res})
                                    else:
                                        res = {"ok": False, "error": "no picture received yet"}
                                else:
                                    if fc.name == "submit_claim":
                                        args["photo_verified"] = bool(state.get("ok"))
                                    res = await asyncio.to_thread(run_tool, fc.name, args)
                                await send({"type": "tool", "name": fc.name, "result": res})
                                resps.append(types.FunctionResponse(id=fc.id, name=fc.name, response=res))
                            await session.send_tool_response(function_responses=resps)

            t1 = asyncio.create_task(from_client())
            t2 = asyncio.create_task(from_gemini())
            done, pending = await asyncio.wait({t1, t2}, return_when=asyncio.FIRST_COMPLETED)
            for p in pending:
                p.cancel()
            for d in done:
                if d.exception():
                    raise d.exception()
    except Exception as e:
        await send({"type": "error", "text": f"{type(e).__name__}: {e}"})
    finally:
        try:
            await ws.close()
        except Exception:
            pass
