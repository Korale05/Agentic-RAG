
from rag_using_chromadb import search_knowledge_base_using_vectorDB
from datetime import datetime
import os
from tavily import TavilyClient
import requests
import json
from Utilities.utilities import log
from rag import search

def get_current_time():
    return datetime.now()

def get_weather(city : str):
    url = f"https://wttr.in/{city}/format=3"
    responce = requests.get(url,timeout=10)
    responce.raise_for_status()   # This will reaise httpsError is something get wrong
    return responce.text
    

def get_my_location():
    return "Benglore"

tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

def web_search(query: str, max_results: int = 3) -> str:
    print(f"[Tool] Searching web for: {query}")
    response = tavily.search(query=query, max_results=max_results)
    results = response.get("results", [])
    if not results:
        return "No results found."
    return "\n\n".join(
        f"Title: {r['title']}\nSnippet: {r['content']}\nLink: {r['url']}"
        for r in results
    )

def search_knowledge_base(query,top_k=5):

    """ More structured way we are sending to the llm so that llm can understand where is the infomartion he was giving that 
        would help to do ciatation to the llm model so that halliculation is not gone happen 
    """

    log(f"Searching Knowledge Base: {query}")
    raw = search_knowledge_base_using_vectorDB(query, top_k)

    ids = raw["ids"][0]
    docs = raw["documents"][0]
    metas = raw["metadatas"][0]
    distances = raw["distances"][0]

    if not docs:
        return "No relevant information found in the knowledge base."

    blocks = []
    for chunk_id, text, meta, dist in zip(ids, docs, metas, distances):
        source_file = meta.get("source", "Unknown") if meta else "Unknown"
        similarity = 1 - dist  

        log(f"Similarity: {similarity:.4f} | Source: {source_file} #{chunk_id}")
        blocks.append(
            f'<source file="{source_file}" chunk="{chunk_id}">\n{text.strip()}\n</source>'
        )

    return "\n\n".join(blocks)



TOOLS = [
    {
        "type" : "function",
        "function" : {
            "name" : "get_current_time",
            "description" : "Returns the current date and time as string",
            "parameters" : { "type" : "object","properties" : {}}
        }
    },
    {
        "type" : "function",
        "function" : {
            "name" : "get_weather",
            "descrption" : "Return the current weather for given city",
            "parameters" : {
                "type" : "object",
                "properties" : {
                    "city" : {
                        "type" : "string",
                        "description" : "The City Name eg.Mumbai,NewYork"
                    },
                },
                "required" : ["city"]
            }
        }
    },
    {
        "type" : "function",
        "function" : {
            "name" : "web_search",
            "description" : "Search on Web for real Time Information such as news , facts , articals ",
            "parameters" : {
                "type" : "object",
                "properties" : {
                    "query" : {
                        "type" : "string",
                        "description" : "The Search query to look up on Web"
                    }
                },
                "required" : ["query"]
            }
        }
    },
    {
        "type":"function",
        "function" : {
            "name" : "get_my_location",
            "description" : "This is the location where i live or my current city name or my location ",
            "parameters" : {
                "type" : "object",
                "properties" : {}
            }
        }
    },
    {
        "type" : "function",
        "function" : {
            "name" : "search_knowledge_base",
            "description" : "Search the company Knowledge base : leave , medical , HR, Hiring Process all company related question it giev you the related chunks on that",
            "parameters" : {
                "type" : "object",
                "properties" : {
                    "query" : {
                        "type" : "string",
                        "description" : "The users question , rewritten as a short , self-contained search query"
                    }
                },
                "required" : ["query"]
            },
        },
    },
]



FUNCTION_NAME_TO_FUNCTION_MAP = {
    "get_current_time" : get_current_time,
    "get_weather" : get_weather,
    "web_search" : web_search,
    "get_my_location" : get_my_location,
    "search_knowledge_base" : search_knowledge_base
}

def run_tool(tool_call):
    try : 
        function_name = tool_call.function.name
        function_arguments = json.loads(tool_call.function.arguments or "{}")

        log(f"🪓 {function_name} : {function_arguments}")

        fn = FUNCTION_NAME_TO_FUNCTION_MAP[function_name]
        result = fn(**function_arguments)
    except Exception as e:
        result = f"Error While running {e}"
    
    return result