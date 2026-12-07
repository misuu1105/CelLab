import os
import json
import subprocess

# 1. Configuration Paths
BASE_DIR = "conversations-macasandrei"
DIRS = {
    "agentic": os.path.join(BASE_DIR, "agentic"),
    "generative": os.path.join(BASE_DIR, "generative")
}
TAKEOUT_PATH = "Takeout/Gemini/Conversations.json" # Update this to your Takeout folder location

# Ensure target folders exist
for path in DIRS.values():
    os.makedirs(path, exist_ok=True)

# 2. Extract from Gemini Web (Takeout JSON)
def fetch_generative_content(conv_name):
    """Parses the downloaded Google Takeout JSON for a matching conversation title."""
    if not os.path.exists(TAKEOUT_PATH):
        return f"Error: Takeout file missing. Please download it and extract to {TAKEOUT_PATH}"
    
    try:
        with open(TAKEOUT_PATH, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        for conv in data:
            # Match the title from your sync_list to the Takeout title
            if conv.get("title") == conv_name:
                output = f"# {conv_name}\n\n"
                
                # Iterate through the messages in the matched conversation
                for message in conv.get("messages", []):
                    # Takeout data structure usually stores sender and text payload
                    role = message.get("sender", "Unknown")
                    text = message.get("text", "")
                    output += f"**{role}**:\n{text}\n\n---\n\n"
                
                return output
                
        return f"Error: Conversation '{conv_name}' not found in Takeout file."
    except json.JSONDecodeError:
        return "Error: Takeout file is corrupted or not valid JSON."

# 3. Extract from Antigravity (Local Agentic Logs)
def fetch_agentic_content(conv_name):
    """Uses a subprocess call to the Antigravity CLI to dump the specific conversation log."""
    try:
        # Calls the local CLI (e.g., 'aghistory export --id [name]')
        # Adjust the command based on your specific Antigravity version's CLI syntax
        result = subprocess.run(
            ["aghistory", "export", "--id", conv_name],
            capture_output=True,
            text=True,
            check=True
        )
        # The CLI outputs the conversation as standard output, which we capture
        return result.stdout
    except subprocess.CalledProcessError as e:
        return f"Error: Antigravity CLI failed to export '{conv_name}'. Details: {e.stderr}"
    except FileNotFoundError:
        return "Error: The Antigravity CLI tool ('aghistory') is not installed or not in your system PATH."

# 4. Core Sync Engine
def sync_conversations(list_filepath="sync_list.txt"):
    if not os.path.exists(list_filepath):
        print(f"Error: {list_filepath} not found. Please create it.")
        return

    with open(list_filepath, "r", encoding="utf-8") as f:
        lines = f.readlines()

    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue 
            
        try:
            conv_type, conv_name = [item.strip() for item in line.split(",", 1)]
        except ValueError:
            print(f"Skipping malformed line: {line}")
            continue

        if conv_type not in DIRS:
            print(f"Unknown type '{conv_type}' for {conv_name}. Skipping.")
            continue

        print(f"Fetching {conv_type} chat: {conv_name}...")
        
        # Route to the correct extraction function
        if conv_type == "generative":
            content = fetch_generative_content(conv_name)
        else:
            content = fetch_agentic_content(conv_name)

        # Write the fetched content to your normalized folder structure
        file_path = os.path.join(DIRS[conv_type], f"{conv_name}.md")
        
        with open(file_path, "w", encoding="utf-8") as out_file:
            out_file.write(content)
            
        print(f"Successfully saved to {file_path}")

if __name__ == "__main__":
    print("Starting synchronization...")
    sync_conversations()
    print("Sync complete.")