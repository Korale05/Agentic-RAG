from math import dist

from click import argument
from openai.resources.containers.files import content
from types import SimpleNamespace
from charset_normalizer import detect
from tool import TOOLS, run_tool
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

message = [
    {
        "role" : "system",
        "content" : "when multiple tool calls are needed, call all them parallel in a single turn,"
    },
    {
        "role" : "system",
        "content" : "give short and consize responce in 20 words and toady is date is 7-12-2026"
    },
    {
        "role" : "system",
        "content" : "give responce in well formated so that it easy to get read"
    }
]


def consume_stream(stream):
    tool_calls = {}
    full_content = []
    for chunk in stream:
        if not chunk.choices:
            continue

        delta = chunk.choices[0].delta

        # If we get the contenet as back no tool calling 
        if delta.content:
            print(delta.content,end="",flush=True)
            full_content.append(delta.content)
        
        # If tool calling is required
        for tc in (delta.tool_calls or []):
            obj = tool_calls.setdefault(
                    tc.index,
                    SimpleNamespace(
                        id=None,
                        function = SimpleNamespace(
                            name = "",
                            arguments = ""
                        )
                    )
                )
            if tc.id : 
                obj.id = tc.id
            if tc.function and tc.function.name:
                obj.function.name +=tc.function.name
            if tc.function and tc.function.arguments:
                obj.function.arguments+=tc.function.arguments
        
    """ Once we get the complete information regarding what all tools are requried or 
        the all contenet we just returen from this function those both value """
    
    return "".join(full_content) , tool_calls

        


while True : 
    print('\n')
    user_input = input("User : ")
    if user_input == "/bye":
        print("Have a Great Day !")
        break
    
    message.append(
        {
            "role" : "user",
            "content" : user_input
        }
    )
    
    stream = client.chat.completions.create(
        model=os.getenv("MODEL_NAME"),
        messages=message,
        stream=True,
        tools=TOOLS,
        parallel_tool_calls=True
    )   
    print("LLM Responce : ",end="")
    
    content ,tool_calls  = consume_stream(stream)

    #  Now we have to execute all the tool and send the result to the llm
    while tool_calls:
        # If tools required  we have to add this information to the context window 
        tool_call_info = []
        for index , value in sorted(tool_calls.items()):
            tool_call_info.append(
                {
                    "id" : value.id,
                    "type" : "function",
                    "function" : {
                        "name" : value.function.name,
                        "arguments" : value.function.arguments
                    }
                }
            )
        message.append(
            {
                "role" : "assistant",
                "tool_calls" : tool_call_info
            }
        )
        for index,value in sorted(tool_calls.items()):
            result = run_tool(value)
            message.append(
                {
                    "role" : "tool",
                    "tool_call_id": value.id,
                    "content" : str(result)
                }
            )
        stream = client.chat.completions.create(
            model=os.getenv("MODEL_NAME"),
            messages=message,
            stream=True,
            tools=TOOLS,
            parallel_tool_calls=True
        )
        content , tool_calls = consume_stream(stream)   
  
    if content:
        message.append(
            {
                "role" : "assistant",
                "content" : str(content)
            }
        )

            





        
        

                

        

        

            
            
        
                

                
        


                    

            
        
                