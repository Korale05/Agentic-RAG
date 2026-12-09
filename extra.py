# With Stream we implemented this 

# standard library imports


from numpy import choose
from types import SimpleNamespace
import os
from datetime import datetime
from pathlib import Path

# Third - Party imports
from openai import OpenAI
from dotenv import load_dotenv


# Local Modules
from tool import TOOLS,FUNCTION_NAME_TO_FUNCTION_MAP, run_tool
from Utilities.utilities import log
from memory import list_chats, load_chat, save_chat


load_dotenv()  # Load all dot env file 

today = datetime.now().strftime("%B %d, %Y")

client = OpenAI(
    base_url=os.getenv("BASE_URL"), #ollama serve
    api_key=os.getenv("API_KEY"),
)


SYSSTEM_MESSAGE = [
    {
        "role" : "system",
        "content" : "Always give the Responce in English"
    },
    {
        "role" : "system",
        "content" : "act as a Enginner and responce within 500 words"
    },
    {
        "role" : "system",
        "content" : f"Today's date is {today}."
    },
    {
        "role" : "system",
        "content" : (
                    "You are a helpful, humble assistant for  employees. "
                    "Answer general questions (programming, science, advice) from your own knowledge. "
                    "Use get_current_time, get_city_weather and get_user_city only for the current time, "
                    "the weather, or the user's city. "
                    "For ANY question about benefits, leave, medical cover, HR, hiring, "
                    "tech processes, incident reports or travel expenses, "
                    "you MUST first call search_knowledge_base. "
                    "Answer company questions ONLY from the text that search_knowledge_base returns. "
                    "Do not use outside knowledge for company facts. "
                    "After the answer, cite the source like (leave_policy.txt #3). "
                    "If the returned text does not contain the answer, say exactly: "
                    "I could not find this in the knowledge base. "
                    "Keep answers under 100 words."
                )
    }
]

system_message_len = len(SYSSTEM_MESSAGE)

message = SYSSTEM_MESSAGE.copy()
chat_file_path = None

""" It can consume the stream chunk by chunk """

def consume_stream(stream ,label_printed):
    full_content = []
    calls = {}

    try : 
        for chunk in stream:
            if not chunk.choices:
                continue

            delta = chunk.choices[0].delta

            # If we get the responce compeltey in content without tool calling
            if delta.content:
                if label_printed == False:
                    print(" 🤖  LLM Responce : ",end="")
                    label_printed = True
                print(delta.content,end="",flush=True)
                full_content.append(delta.content)
            
            # If we get the tool calling in that chunk we added to the dict
            for tc in (delta.tool_calls or []):
                obj = calls.setdefault(
                    tc.index,
                    SimpleNamespace(
                        id = None,
                        function = SimpleNamespace(
                            name = "",
                            arguments = ""
                        )
                    )
                )
                if tc.id:
                    obj.id = tc.id

                if tc.function and tc.function.name:
                    obj.function.name += tc.function.name
                
                if tc.function and tc.function.arguments:
                    obj.function.arguments +=tc.function.arguments

    except KeyboardInterrupt as k:
        print("\n\n  { Stopped By You }")
        calls.clear()
            
        
    return "".join(full_content) , calls

def give_title(message)->str:
    last_input = {
        "role" :"user",
        "content" : "I want to summerize whole this chat into in 1 sentence max(10 words) so that any user can understand what conversation is happen i this chat after seeying this "
    }
    message.append(last_input)
    responce = client.chat.completions.create(
        model=os.getenv("MODEL_NAME"),
        messages=message,
    )
    content = responce.choices[0].message.content.strip()
    print(content)
    return content


exiting_chat = list_chats()
last_file = None

if exiting_chat:
    last_file = exiting_chat[0]
    ans = input(f"{exiting_chat[0]['title']} you want to load this previous chat (Y/N)?").strip().lower()
    if ans == "y":
        chat_file_path = last_file['path']
        data = load_chat(chat_file_path)
        message = message +data["message"]
        print(f"Resumed : {last_file['title']} ( {len(data['message'])} message)")



      
while True : 

    user_input = input(" 🤓  Onkar : ").strip()

    command = user_input.lower()
    # Now we can handle commands for this /new , /chats , /resume / 
    if(command == "/bye"):
        new_message = message
        title = give_title(message)
        chat_file_path = save_chat(chat_file_path,new_message[system_message_len:-1],title)
        print(f"This chat is saved  [ {chat_file_path} ]")
        print("Have a Grate day !")
        break
    if(command == "/new"):
        message = SYSSTEM_MESSAGE.copy()
        print("Started a New Chat !")
        chat_file_path = None
        continue
    if (command == "/chats"):
        chats = list_chats()
        if chats:
            for i , chat in enumerate(chats):
                print(f" {i+1} . {chat['title']}")
        else :
            print("No chat found !")
        continue
    if (command == "/resume"):
        chats = list_chats()
        if chats:
            for i , chat in enumerate(chats):
                print(f" {i+1} . {chat['title']}")
        else :
            print("No chat found !")
            continue
        choice = input("Enter the chat number to Resume :")

        if choice.isdigit() and int(choice) <= len(chats) :
            choice = int(choice)
            chat_file_path = chats[choice-1]["path"]
            data = load_chat(chat_file_path)
            if data is None:
                print("Chat is not able to load due to empty chat")
                continue
            message = SYSSTEM_MESSAGE.copy()+data["message"]
            print(f"{choice}.{chats[choice-1]['title']} is lodaded..")
        else :
            print(f"Enter the valid chat no !")
        continue
    if(command == "/delete"):
        chats = list_chats()
        if chats:
            for i , chat in enumerate(chats):
                print(f" {i+1} . {chat['title']}")
        else :
            print("No chat found !")
            continue
        choice = input("Enter the chat number to Delete :")
        if choice.isdigit() and int(choice) <= len(chats) :
            choice = int(choice)
            file_path = Path(chats[choice-1]["path"])
            file_path.unlink(missing_ok=True)
            continue




        
    label_printed= False
    message.append(
        {
            "role" : "user",
            "content" : user_input
        }
    )   
    stream = client.chat.completions.create(
        model=os.getenv("MODEL_NAME"),
        messages=message,
        tools=TOOLS,
        stream=True
    )

    full_content , calls = consume_stream(stream , label_printed)

    """
        If we get the calls we have to append this calls to the context window so , next time we added llm can understand what 
        tool calls he tell me to execcute 

    """
    
    while calls :
        full_call_info = []
        for index , value in sorted(calls.items()):
            """ We store all tool call info in proper formate """
            full_call_info.append(
                {
                    "id" : value.id,
                    "type" : "function",
                    "function" : {
                        "name" : value.function.name,
                        "arguments" : value.function.arguments
                    }
                }
            )
        """ We appended to the context window what are the tools are requried by the llm """
        message.append(
            {
                "role" : "assistant",
                "tool_calls" : full_call_info
            }
        )

        """ Now we can calcuate the result of each tool call and send to the llm through context window """
        for index , value in sorted(calls.items()):
            result = run_tool(value)
            message.append(
                {
                    "role" : "tool",
                    "tool_call_id" : value.id,
                    "content" : str(result)
                }
            )
        """ Send this context window once again to the llm and get the responce """
        stream = client.chat.completions.create(
            model=os.getenv("MODEL_NAME"),
            messages=message,
            tools=TOOLS,
            stream=True
        )
        full_content , calls = consume_stream(stream,label_printed)

    """ If the lllm responce with the contenet append to this into context window  """ 
    if full_content : 
        message.append(
            {
                "role" : "assistant",
                "content" : full_content
            }
        )
    print("\n")


    
    
        


