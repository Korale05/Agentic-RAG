from tool import TOOLS
from tabnanny import check
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

stream = client.chat.completions.create(
    model=os.getenv("MODEL_NAME"),
    messages=[{"role": "user", "content": "what is the weather of pune "}],
    stream=True,
    tools=TOOLS
)

full_response = []

try:
    for chunk in stream:
        # Guard against empty choices (e.g., final metadata/usage chunks)
        if not chunk.choices:
            continue

        # piece = chunk.choices[0].delta.content
        # if piece:
        #     print(piece, end="", flush=True)  # flush=True forces immediate output
        #     full_response.append(piece)
        if chunk.choices[0].delta.tool_calls:
            print(chunk)
            print("-----------------------------------------------------------------")

except KeyboardInterrupt:
    print("\n[Stopped by user]")

finally:
    print()  # Move terminal cursor to a clean new line

final_text = "".join(full_response)