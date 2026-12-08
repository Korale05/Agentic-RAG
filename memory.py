from dotenv import load_dotenv
import os
from datetime import datetime
import json

load_dotenv()

CHAT_FOLDER = os.getenv("CHAT_FOLDER")


# Load one chat , 
def load_chat(path):
    with open(path,"r",encoding="utf-8") as f:
        data = json.load(f)
    return data

# List Saved chats most recelty used first
def list_chats():
    chats = []
    if not os.path.exists(CHAT_FOLDER):
        return []
    for fname in os.listdir(CHAT_FOLDER):
        if not fname.endswith(".json"):
            continue
        path = os.path.join(CHAT_FOLDER,fname)
        data = load_chat(path)
        if data is None:
            print(f"Skiped Un redable chat file")
            continue
        chats.append(
            {
                "path" : path,
                "title" : data.get("title")[:40],
                "updated" : data.get("updated",""),
                "count" : len(data["message"])
            }
        )
    chats.sort(key=lambda c : c["updated"],reverse=True)
    return chats
        
#Save the chat, path = None meas new chat is created ,
# if not path none  = means old chat is resume we have to appen this message to in that 
"""
When it exit from the chat it make one request to the llm summerise this chat and we put title for this chat 
"""
def save_chat(path,message,title):
    os.makedirs(CHAT_FOLDER,exist_ok=True)
    if path is None:
        filename = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        path = os.path.join(CHAT_FOLDER,f"{filename}.json")

    data = {
        "title" : title,
        "updated" : datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "message" : message
    }
    # Write a Temperaroy file first , then replace the real file in one step
    temp_path = path + ".tmp"
    with open(temp_path,"w",encoding="utf-8") as f:
        json.dump(data,f,indent=4)
    os.replace(temp_path,path)

    return path
