from google import genai
from google.genai.types import HttpOptions

client = genai.Client(
    http_options=HttpOptions(api_version="v1")
)

for job in client.tunings.list():
    name = getattr(job, "name", "")
    display_name = getattr(job, "display_name", "")
    
    if "iris-week10" in str(display_name) or "iris-week10" in str(name):
        print("=" * 70)
        print("NAME:", name)
        print("DISPLAY:", display_name)
        
        try:
            full = client.tunings.get(name=name)
            print("BASE MODEL:", full.base_model)
            print("TUNED MODEL:", full.tuned_model.model)
            print("ENDPOINT:", full.tuned_model.endpoint)
        except Exception as e:
            print("ERROR:", e)
