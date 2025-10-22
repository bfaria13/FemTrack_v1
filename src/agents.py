import os
import json
import time
from dotenv import load_dotenv
import requests
import numpy as np
from typing import Dict, List, Optional, Tuple
from typing_extensions import TypedDict
from pydantic import BaseModel
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_openai import ChatOpenAI

from .ocr_extractor import extractContent

from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')

# Load environment variables from .env (if present)
load_dotenv()

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def semantic_search(query: str, sentences: List[str], threshold: float, topk:int=3) -> List[Tuple[str, float]]:
    """
    Returns top_k most similar sentences to the query.
    """
    query_emb = model.encode(query)
    embeddings = model.encode(sentences)
    similarities = [cosine_similarity(query_emb, enc) for enc in embeddings] #model.similarity(query_emb, embeddings)[0].tolist()
    results = list(zip(sentences, similarities))
    results = [t for t in results if t[1] > threshold]
    results = sorted(results, key=lambda x: x[1], reverse=True)
    return results[:topk]

# Initialize LLM
llm = ChatOpenAI(
    model=os.environ.get("MODEL_NAME"),
    temperature=0.1,
    base_url="https://api.studio.nebius.com/v1/",
    api_key=os.environ.get("NEBIUS_API_KEY")
)

class State(dict):
    filepath: str
    raw: str
    structured: Dict[str, str] 
    testnames: List[str]
    found_ref: Dict[str, list]
    to_search: List[str]
    analysis: Dict[str, str]
    correlations: str
    recommendations: str
    plan: str
    form: str

def route_based_on_condition(state: State):
    result = state.get("raw")
    if result == "Unsupported file format.":
        return "end"
    else:
        return "next_agent"

def agent1(state: State):
    filepath = state.get('filepath', '')
    outname = str(int(time.time()))
    ocr_extractor = extractContent(filepath, outname+'.txt')
    # reader = easyocr.Reader(['pt','en', 'ru'], gpu=False) # this needs to run only once to load the model into memory
    # content = reader.readtext(filepath)
    content = ocr_extractor.extraction()
    state['raw'] = content
    return state

def agent2(state: State):
    class outputStr(BaseModel):
        output: Dict[str, str]

    parser = PydanticOutputParser(pydantic_object=outputStr)
    output_schema = parser.get_format_instructions()
    
    prompt = PromptTemplate.from_template("""
        Extract all test name and its result from the raw content you can identify.
        Organize the output as a dict with test name as key and its results/value as a value.
        Review your extraction to guarantee the extraction only for the correct test name and its 
        correspondent result. Any other info like reference values should be discarded.
        Content:
        {content}
                                          
        Output schema:
        {output_schema}
        """)
    llm_agent2 = llm.bind_tools([outputStr], tool_choice="outputStr")
    chain = prompt | llm_agent2 
    raw_content = state.get('raw', '')
    if not raw_content.strip():
        raise ValueError("No raw content provided for extraction.")

    output = chain.invoke({"content": raw_content, "output_schema":output_schema})
    results = output.content
    print('\n\nCONTENT: ', type(results))

    #results = output.tool_calls[0]["args"]
    if isinstance(results, str):
        results = eval(results)
    
    state["structured"] = results.get('output', {})
    print('AGENT2: ', state)
    return state

def kb_agent(external_tests: list):
    """
    Agent that searches the LOINC Knowledge Base API for test names.
    Documentation: https://loinc.org/kb/api/search-api/
    """    
    def search_loinc_kb(test_name: str) -> Dict:
        """
        Search the LOINC KB API for a specific test name.
        
        Args:
            test_name (str): The name of the test to search for
            
        Returns:
            Dict: The search results from LOINC KB
        """
        url = "https://loinc.org/kb/api/search"
        
        # Parameters as specified in the LOINC API documentation
        params = {
            "q": test_name,
            "limit": 5,  # Limit results to top 5 matches
            "scroll": "false",
            "fields": "all"  # Get all available fields
        }
        
        try:
            response = requests.get(url, params=params)
            response.raise_for_status()  # Raise exception for bad status codes
            return response.json()
        except requests.RequestException as e:
            print(f"Error searching LOINC KB for {test_name}: {str(e)}")
            return {}
    
    def save_kb_result(test_name: str, result: Dict):
        """Save the KB search result to local database"""
        os.makedirs("./database/kb", exist_ok=True)
        file_path = f"./database/kb/{test_name.lower()}.json"
        
        with open(file_path, 'w') as f:
            json.dump(result, f, indent=2)
    
    # Process external tests that need KB lookup
    kb_results = {}
    
    for test_name in external_tests:
        # Search LOINC KB for each test
        result = search_loinc_kb(test_name)
        
        if result:
            # Save result to local KB database
            save_kb_result(test_name, result)
            kb_results[test_name] = result
    
    return kb_results

def checker(state: State):
    current_keys = [x.lower() for x in state["structured"].keys()]
    ref_keys = os.listdir("./database/kb/")
    found_ref = {}
    to_search = []
    for k in current_keys:
        sim_ref = semantic_search(k, ref_keys, threshold=0.75, topk=2)
        if len(sim_ref) > 0:
            found_ref[k] = [x for x,y in sim_ref]
        else:
            to_search.append(k)

    state['testnames'] = current_keys
    state["found_ref"] = found_ref
    state["to_search"] = to_search
    if to_search:
        kb_results = kb_agent(to_search)

    return state

def load_kb_file(test_name: str) -> Optional[Dict]:
    """
    Load the knowledge base JSON file for a specific test.
    
    Args:
        test_name (str): Name of the test to load knowledge base for
        
    Returns:
        Optional[Dict]: Dictionary containing the knowledge base data if found,
                       None if file doesn't exist or has invalid JSON
    """
    try:
        file_path = f"./database/kb/{test_name.lower()}.json"
        if not os.path.exists(file_path):
            print(f"Knowledge base file not found for test: {test_name}")
            return None
            
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            return data
            
    except json.JSONDecodeError:
        print(f"Invalid JSON format in knowledge base file for test: {test_name}")
        return None
    except Exception as e:
        print(f"Error loading knowledge base for test {test_name}: {str(e)}")
        return None

def agent3(state: State):
    class outputStr(BaseModel):
        output: str
    
    prompt = PromptTemplate.from_template("""
        You are a smart lab test analyzer that evaluate the test result according to the reference values.
        You should make a friendly analysis generanting a response supported by scientific evidences.
        Make your response short, concise and very informative only with which is really essential. Maximum of 50 words. 
        Test name and result:
        {testname}: {result}
        References:
        {reference}
        """)

    #llm_agent3 = llm.bind_tools([outputStr], tool_choice="outputStr")
    chain = prompt | llm 
    analysis = {}
    for testname, value in state["structured"].items():
        ref_files = state["found_ref"].get(testname, [])
        if ref_files:
            refs = [load_kb_file(f) for f in ref_files]
        else:
            refs = [load_kb_file(testname)]

        output = chain.invoke({"testname": testname, "result": value, "reference": refs})
        results = output.content
        analysis[testname] = results

    state["analysis"] = analysis
    return state

def agent4(state: State):
    """Agent 4: make correlations and inferences considering the teste analysis and user history. Calculate RLI"""
    class outputStr(TypedDict):
        output: str
    
    prompt = PromptTemplate.from_template("""
        You are a smart analyzer that evaluate all the result analysis identifying crosscorrelations between related tests and
        considering the health user history. Also, you should calculate the empirical value for RLI based on user health.
        Consider RLI as a Reproductive Longevity Index (RLI) combining hormones levels, sleep quality, stress, and nutrition 
        into a simple dynamic score reflecting biological vitality. The index rises with recovery, falls with chronic overload.
                                          
        You should return a response with the cross correlation between factor and RLI score. 
        Make your response short, concise and very informative only with which is really essential. Maximum of 100 words. 
        Result analysis:
        {result}
        Health history:
        {history}
        """)
    
    llm_agent4 = llm.bind_tools([outputStr], tool_choice="outputStr")
    chain = prompt | llm_agent4 
    output = chain.invoke({"result": state["analysis"], "history": ""})
    results = output.tool_calls[0]["args"]
    state["correlations"] = results.get('output', '')
    return state

def agent5(state: State):
    """Agent 5: make the recommendations from the analysis"""
    class outputStr(TypedDict):
        output: str
    
    prompt = PromptTemplate.from_template("""
        You are a smart analyzer that evaluate all the result analysis and conclusions, and user health history to
        write a list of recommendations for the user.
                                        
        You should return a response with the list of recommentations based on the whole analysis covering the main points below:
        - Main biomarkers, habits, and emotions to show early signs of accelerated aging and help women take gentle, informed action.
        - Sleep pattern and emotional stability
        - Hormonal balance and gentle physical activity
        - Suggests which specialist to visit — endocrinologist, gynecologist, and/or nutritionist — based on personalized patterns.

        NEVER make a diagnose, just friendly suggestions from the clinical and history user health data.                                         
        Make your response short, concise and very informative only with which is really essential. Maximum of 200 words. 
        Result analysis:
        {result}

        Health history:
        {history}
        """)
    
    llm_agent5 = llm.bind_tools([outputStr], tool_choice="outputStr")
    chain = prompt | llm_agent5 
    output = chain.invoke({"result": state["analysis"], "history": ""})
    results = output.tool_calls[0]["args"]
    state["recommendations"] = results.get('output', '')
    return state

def agent6(state: State):
    """Agent 6: create the personalized plan considering how the user fulfilled the past plans"""
    class outputStr(TypedDict):
        output: str
    
    prompt = PromptTemplate.from_template("""
        You are a smart recommender writter that evaluate the correlations, recommendations and the health user 
        history to prepare a personalized programs as an adaptive short-term plans for: better sleep, hormonal balance, 
        gentle physical activity and emotional stability. Always citing credible studies from SWAN, Menopause Society and/or PubMed
        to support every recommendation confidently. 
                                  
        You should return a structured plan aiming to prevent precoce aging and help women take gentle, informed action about herself
        health associating with her habits, emotions and clinical tests to get an evidence-based lifestyle interventions improving 
        hormonal resilience, e.g., tracking, educates and motivates through transparent and data-backed insights.
        
        NEVER make a diagnose, just friendly write a smart personalized plan.                                         
        Make your response organized and clear, concise and very informative only with which is really essential. Maximum of 400 words. 
        Correlations:
        {correlations}
                                          
        Recommendations:
        {recommendations}

        Health history:
        {history}
        """)
    
    llm_agent6 = llm.bind_tools([outputStr], tool_choice="outputStr")
    chain = prompt | llm_agent6
    output = chain.invoke({"correlations": state["correlations"], "recommendations": state["recommendations"], "history": ""})
    results = output.tool_calls[0]["args"]
    state["plan"] = results.get('output', '')
    return state

def agent7(state: State):
    """Agent 7: create an smart form based on the personalized plan."""
    class outputStr(TypedDict):
        output: Dict[str, str]
    
    prompt = PromptTemplate.from_template("""
        Based on the plan below, you should create a check list form to allow the user following her progress
        for each part and activity suggested in the plan.
        Write the smart form in an html based on the following format:
        - Divided into subsections (main parties) for each different aim identified
        - Each subsection should contain the title with the general aiming, the set of activities with the questions and answers 
            options to track the progress for each one.
        Example:
        ---
        <h1>Smart Form</h1>
        <h3>🛌 Sleep Quality Improvement Plan</h3>
        <h4>1. 🕰️ Establish a Consistent Sleep Schedule</h4>
            ☐ Go to bed and wake up at the same time every day—even on weekends.
            ☐ Prioritize waking up at the same time daily to regulate your internal clock.

        <h4>2. 🌅 Create a Relaxing Bedtime Routine</h4>
            ☐ Wind down with calming activities like:
                ☐ reading
                ☐ gentle stretching
                ☐ meditation
                ☐ other
            ☐ Avoid stimulating activities (e.g., intense exercise, work, or screen time) at least 1 hour before bed.

        <h4>3. 🌙 Optimize Your Sleep Environment</h4>
            ☐ Keep your bedroom cool, quiet, and dark.
            ☐ Use blackout curtains, white noise machines, or earplugs if needed.
            ☐ Invest in a comfortable mattress and pillows.

        <h4>4. 📵 Limit Screen Time Before Bed</h4>
            ☐ Avoid phones, tablets, and TVs at least 30–60 minutes before sleep.
            ☐ Blue light from screens can disrupt melatonin production and delay sleep onset.
        ---

        This example is just an example! You should generate the best smart form in HTML as you can.
        Make your response organized and clear, very informative only with which is really essential and visually attractive. 
        Return only the HTML code.
             
        Original Plan:
        {plan}
        """)
    
    llm_agent6 = llm.bind_tools([outputStr], tool_choice="outputStr")
    chain = prompt | llm_agent6
    output = chain.invoke({"plan": state["plan"]})
    results = output.tool_calls[0]["args"]
    state["form"] = results.get('output', '')
    return state

