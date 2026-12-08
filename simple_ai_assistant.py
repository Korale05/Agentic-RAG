
# Withut Stream we implement this 


# standard library imports
import os
from datetime import datetime

# Third - Party imports
from openai import OpenAI
from dotenv import load_dotenv


# Local Modules
from tool import TOOLS,FUNCTION_NAME_TO_FUNCTION_MAP, run_tool
from Utilities.utilities import log


load_dotenv()  # Load all dot env file 

today = datetime.now().strftime("%B %d, %Y")

client = OpenAI(
    base_url=os.getenv("BASE_URL"), #ollama serve
    api_key=os.getenv("API_KEY"),
)


message = [
    {
        "role" : "system",
        "content" : "Always give the Responce in English"
    },
    {
        "role" : "system",
        "content" : "act as a Enginner and responce within 100 words"
    },
    {
        "role" : "system",
        "content" : f"Today's date is {today}."
    }
]


while True : 
    user_input = input("🤓 Onkar : ")
    if(user_input == "/bye"):
        print("Have a Grate day !")
        break
    
    message.append(
        {
            "role" : "user",
            "content" : user_input
        }
    )   
    
    responce = client.chat.completions.create(
        model=os.getenv("MODEL_NAME"),
        messages=message,
        tools=TOOLS
    )
    
    msg = responce.choices[0].message
    
    max_steps = 5  # Maximum number time we call a single tool 
    steps = 0

    log("")

    # Tool Calling is there
    while msg.tool_calls and steps < max_steps:
        steps+=1
        message.append(msg)

        log(f"Step {steps} : model requested {len(msg.tool_calls)}")

        for tool_call in msg.tool_calls:
            
            result = run_tool(tool_call)

            log(f"   ↪️    {result}")
            message.append(
                {
                    "role" : "tool",
                    "tool_call_id" : str(tool_call.id),
                    "content" : str(result)
                }
            )
        
        # Second Call to LLM 
        responce = client.chat.completions.create(
            model=os.getenv("MODEL_NAME"),
            messages=message,
            tools=TOOLS,
        )
        msg = responce.choices[0].message

    if steps == max_steps : 
        fallback = "Sorry Tool Chaining is Too Long we fallback"
        message.append(
            {
                "role" : "assistant",
                "content" : fallback
            }
        )
        print("LLM Responce : ",fallback)
        continue
    
    message.append(
        {
            "role" : "assistant",
            "content" : msg.content
        }
    )
                    
    print("🤖 LLM Responce : ",msg.content)

        


