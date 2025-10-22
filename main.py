import uuid
import time
import pandas as pd
import argparse

from src.graph import compiler
from src.agents import State

agentic_analyzer = compiler()

def parse_arguments():
    parser = argparse.ArgumentParser(
        description='FemTrack - Personal Health Tracking System',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '-u', '--user',
        type=str,
        help='User ID to load data for',
        required=False
    )

    # parser.add_argument(
    #     '--action',
    #     choices=['analyzer', 'update', 'dashboard'],
    #     default='view',
    #     help='Action to perform: analyzer data, update plan, or display dashboard'
    # )
        
    return parser.parse_args()

def load_user(user_id: str):
    df = pd.read_csv("./database/personal/personal_registration.csv")
    df = df[df.user_id == user_id]
    try:
        df = df.sort_values(by='created_data')
    except:
        pass
    return df

def smart_anamnesis(answers: dict):
    questions = {
        "How are you feeling today?": {
            "options": ["1", "2", "3", "4", "5"],
            "display": "1: 😀  2: 🙂  3: 😐  4: 🙁  5: 😢"
        },
        "How long did you sleep last night?": {
            "options": ["1", "2", "3", "4"],
            "display": "1: <5hs  2: 5-6:59hs  3: 7:00-8hs  4: >8h"
        },
        "Are you feeling sick?": {
            "options": ["1", "2"],
            "display": "1: 👍 Yes  2: 👎 No"
        },
        "If you want, describe what are you feeling": {
            "options": None,  # Free text
            "display": "(Free text, press Enter to skip)"
        }
    }
    
    print("### Before starts ###")    
    for question, config in questions.items():
        while True:
            print(f"\n{question}")
            print(f"Options: {config['display']}")
            answer = input("Your answer: ").strip()
            
            # If it's a free text question or the answer is valid
            if config['options'] is None or answer in config['options']:
                answers[question] = answer
                break
            elif answer == "":
                answers[question] = "No answer"
                break
            else:
                print(f"Invalid option. Please choose from the available options.")
    
    return answers

def router(answers: dict):
    questions = {
        "What would you like to do today?": {
            "options": ["1", "2", "3"],
            "display": "1: Analyze a lab exam  2: Update a previous personalized plan  3: Display the dashboard"
        }
    }
    
    print("### Starting... ###")    
    for question, config in questions.items():
        while True:
            print(f"\n{question}")
            print(f"Options: {config['display']}")
            answer = input("Your answer: ").strip()
            
            # If it's a free text question or the answer is valid
            if config['options'] is None or answer in config['options']:
                break
            elif answer == "":
                answer = "No answer"
                break
            else:
                print(f"Invalid option. Please choose from the available options.")
    
    match answer:
        case "1":
            ## Agentic system execution
            filepath = input("Give me the complete filepath for your lab test (PDF or Image): ")
            state = State({'filepath':filepath})
            
            output = agentic_analyzer.invoke(state)
            return answers | output
        case "2":
            return "Not implemented yet"
        case "3":
            return "Not implemented yet"
        case _:
            return "Not implemented yet"
    return answers

def main():
    args = parse_arguments()
    created_at = int(time.time())
    if not args.user:
        user_id = str(uuid.uuid4())
        print(f"It's your personal id: {user_id}")
    else:
        user_id = args.user
    
    answers = {"user_id": user_id, 'created_at': created_at}

    user_data = load_user(user_id)
    if user_data.empty:
        print("### Collecting personal data ###")
        print("Give me the following personal infos: ")
        # Collect user information once
        for i in ["name", "email", "age", "sex"]:
            answer = input(f"Enter your {i}: ")
            answers[i] = answer
            
        # Saving the answers to CSV file
        df = pd.DataFrame([answers])
        df.to_csv("./database/personal/personal_registration.csv", mode='a', header=False, index=False)
        print("\nPersonal data saved successfully!")
        
        # Reload user data to confirm
        user_data = load_user(user_id)
        # print("\nYour registered information:")
        # print(user_data)

    ## 
    answers = smart_anamnesis(answers)

    ##
    answers = router(answers)
    print("### Your personalized plan##\n")
    print(answers.get('plan', 'Error'))

    ## save to user history
    df = pd.DataFrame([answers])
    df.to_csv("./database/personal/personal_registration.csv", mode='a', header=False, index=False)
    print("\nFinish successfully!")
    
if __name__ == "__main__":
    main()
