import io
import os
from stability_sdk import client
import stability_sdk.interfaces.gooseai.generation.generation_pb2 as generation
from PIL import Image

# Put your Stability API key here
os.environ["STABILITY_KEY"] = "sk-gsfzdRFTW8gPQwi7poc4Ideeq1PUn1WKMQvpWPdoRXjCLjAg"

stability_api = client.StabilityInference(
    key=os.environ["STABILITY_KEY"],
    verbose=True,
    engine="stable-diffusion-xl-1024-v1-0"  # ✅ updated engine
)

prompt = "American tourister blue color school bag with american tourister wordsin that"

answers = stability_api.generate(
    prompt=prompt,
    steps=30,
    cfg_scale=8.0,
)

for resp in answers:
    for artifact in resp.artifacts:
        if artifact.type == generation.ARTIFACT_IMAGE:
            img = Image.open(io.BytesIO(artifact.binary))
            img.save("generated.png")
            print("✅ Image saved as generated.png")
