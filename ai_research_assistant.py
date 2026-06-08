import os
import requests
import asyncio
import aiohttp
from dotenv import load_dotenv
from bs4 import BeautifulSoup
import tiktoken
from openai import OpenAI
from langchain_text_splitters  import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_classic.memory import ConversationBufferMemory


load_dotenv()
API_KEY = os.environ['OPENAI_API_KEY']
MODEL = os.environ['MODEL']
client = OpenAI(api_key=API_KEY)

async def fetch(session, url):
    async with session.get(url) as response:
        return await response.text()

async def gather_info_multi_source(topic):
    urls= [
        f"https://en.wikipedia.org/wiki/{topic.replace(' ', '_')}",
        f"https://www.britannica.com/technology/{topic.replace(' ', '_')}",
        f"https://www.sciencedaily.com/search/?keyword={topic.replace(' ', '+')}"
    ]
    async with aiohttp.ClientSession() as session:
        tasks = [fetch(session,url) for url in urls]
        responses = await asyncio.gather(*tasks)

    all_text = ""
    for html in responses:
        soup = BeautifulSoup(html, 'html.parser')
        paragraphs = soup.find_all('p')
        text = ''.join([p.get_text() for p in paragraphs])
        all_text = all_text + text + "\n\n"

    return truncate_text(all_text, max_tokens=4000)

def research_assistent_advanced(topic):
    info = asyncio.run(gather_info_multi_source(topic))
    kb=create_knowledge_base(info)
    memory= ConversationBufferMemory(return_messages=True)
    return kb,memory

def gather_information(topic):
    url=f"https://en.wikipedia.org/wiki/{topic.replace(' ', "_")}"
    headers = {
    "User-Agent": "AIResearchAssistant/1.0 (contact: chauhann594@gmail.com)"
    }
    print("hitting url:",url)
    print("                                                     ")
    print(".....................................................")
    response = requests.get(url, headers = headers, timeout = 30)
    print("got the response from wiki.......................................")
    print("                                                     ")
    print(".....................................................")    
    soup = BeautifulSoup(response.content ,'html.parser')
    print("                                                     ")
    print(".....................................................")
    paragraph = soup.find_all('p')
    text = ' '.join([p.get_text() for p in paragraph])

    print("Analyzing info...............")
    analyzed_info = analyze_information(text)
    print("Analyzed Info",analyzed_info)

    summary = generate_summary(analyzed_info)

    print("Summary.......................................................................................................")
    print(summary)
    return text

def truncate_text(text, max_tokens = 2000):
    words = text.split()
    return ' '.join(words[:max_tokens])

def analyze_information(info):

    truncated_info = truncate_text(info, 500)

    prompt = f"""
    Summarize the key points from this text:

    {truncated_info}

    Key Points:
    """

    response = client.responses.create(
        model=MODEL,
        input=prompt
    )

    return response.output_text

def evaluate_agent(topic,kb):
    client=OpenAI(api_key=API_KEY)
    test_queries=[f"What is {topic}?",
                   f"What are the main application of {topic}?",
                   f"What are the challenges in {topic}?"]
    scores=[]
    for query in test_queries:
        result=query_knowledge_base(query,kb)
        evaluation_prompt=f"""
        Evaluate the following query:{query} for relevance and accuracy in relation to response.
        Response:{result}
        Score the response from 1 to 10 (10 being perfect).
        Provide only the numeric score without any aditional text or explanation.
        """
        try:
            response = client.responses.create(
                model=MODEL,
                input=evaluation_prompt
            )
            print(f"Response from evaluation:{response.output_text}")
            score=int(response.output_text.strip())
            if 1<=score<=10:
                scores.append(score)
            else:
                print(f"Skipping this invalid score..{score}")
        except ValueError as e:
            print(f"Error processing score:  {e}. Skipping this Evaluation...")

    if scores:
        return sum(scores)/len(scores)
    else:
        return "Unable to calculate score due to errors in evaluation."    
        



def generate_summary(analysis):

    prompt = f""" Based on the following ananlysis: 
             {analysis} 
             Create a concise summary."""

    response = client.responses.create(model=MODEL, input = prompt)

    return response.output_text

def create_knowledge_base(text):
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    texts = text_splitter.split_text(text)
    embeddings = OpenAIEmbeddings()
    knowledge_base = FAISS.from_texts(texts, embeddings)
    return knowledge_base

def query_knowledge_base(query, kb):
    docs = kb.similarity_search(query, k=3)
    return "\n\n".join(
    doc.page_content for doc in docs
    )



def query_with_memory(query, kb, memory):
    try:
        # Retrieve relevant information from knowledge base
        result = query_knowledge_base(query, kb)

        # Store user message
        memory.chat_memory.add_user_message(query)

        # Token limits
        max_output_tokens = 256
        max_prompt_tokens = 4097 - max_output_tokens - 100

        query_result_tokens = (
            num_tokens_from_string(query)
            + num_tokens_from_string(result)
        )

        available_context_tokens = (
            max_prompt_tokens - query_result_tokens
        )

        # Build context from most recent messages
        context = ""
        context_tokens = 0

        for message in reversed(memory.chat_memory.messages):
            message_text = (
                f"{message.type}: {message.content}\n"
            )

            message_tokens = num_tokens_from_string(
                message_text
            )

            if (
                context_tokens + message_tokens
                > available_context_tokens
            ):
                break

            context = message_text + context
            context_tokens += message_tokens

        response_prompt = f"""
        Given the conversation history and the latest query, provide a coherent response.

        Conversation History:
        {context}

        Latest Query:
        {query}

        Latest Result:
        {truncate_to_token_limit(result, 500)}

        Coherent Response:
        """

        response = client.responses.create(
            model=MODEL,
            input=response_prompt,
            temperature=0.7,
            max_output_tokens=max_output_tokens
        )

        final_response = response.output_text

        # Store AI response in memory
        memory.chat_memory.add_ai_message(
            final_response
        )

        return final_response

    except Exception as e:
        print(
            f"Error generating response: {e}"
        )

        return (
            "I apologize, but I encountered "
            "an error while processing your query. "
            "Could you please try again?"
        )


def num_tokens_from_string(
    string: str,
    encoding_name: str = "cl100k_base"
) -> int:
    """
    Returns the number of tokens in a string.
    """

    encoding = tiktoken.get_encoding(
        encoding_name
    )

    return len(
        encoding.encode(string)
    )


def truncate_to_token_limit(
    text: str,
    max_tokens: int
) -> str:
    """
    Truncate text to fit within a token limit.
    """

    encoding = tiktoken.get_encoding(
        "cl100k_base"
    )

    tokens = encoding.encode(text)

    if len(tokens) <= max_tokens:
        return text

    return encoding.decode(
        tokens[:max_tokens]
    )

def research_assistant_with_memory(topic):
    print(f"Gathering information on {topic}...")
    info = gather_information(topic)
    kb = create_knowledge_base(info)
    memory=ConversationBufferMemory(return_messages= True)
    return kb,memory

def research_assistant_evaluation(topic):
    query = f"What is {topic}?"
    info = gather_information(topic)
    kb = create_knowledge_base(info)
    result = query_knowledge_base(query, kb)
    print(f"Query result: {result}")
    score =evaluate_agent(topic,kb)
    print(f"score:{score}")

def research_assistant_optimized(topic):
    info = asyncio.run(gather_info_multi_source(topic))
    kb = create_knowledge_base(info)
    summary = generate_summary(info)
    memory = ConversationBufferMemory(return_messages=True)
    return kb, memory, summary

def fine_tuned_query(query, kb, memory, summary):
    result = query_knowledge_base(query, kb)
    memory.chat_memory.add_user_message(query)
    context = "\n".join([f"{m.type}: {m.content}" for m in memory.chat_memory.messages[-
    3:]])
    response_prompt = f"""
    Given the topic summary, conversation history, and the latest query, provide a coherent
    and informed response.
    Topic summary:
    {truncate_text(summary, max_tokens=500)}
    Conversation history:
    {context}
    Latest query: {query}
    Latest result: {truncate_text(result, max_tokens=300)}
    Coherent and informed response:
    """
    response = client.responses.create(
            model=MODEL,
            input=response_prompt,
            temperature=0.7,
            max_output_tokens=2000
        )
    memory.chat_memory.add_ai_message(response.output_text)
    return response.output_text




if __name__ == '__main__':
    topic = "Artificial Intelligence"
    print(f"Gathering information on {topic}...")
    kb,memory,summary = research_assistant_optimized(topic)

    queries=[
        f"What is {topic}?",
        f"What are the main application of {topic}?",
        f"What are the challenges in {topic}?"
    ]

    for query in queries:
        response = fine_tuned_query(query, kb, memory,summary)
        print(f"query: {query}")
        print(f"response: {response}")

    



