import json
from pathlib import Path
import csv

def grid_to_string(grid):
    result = [
        str(num) if num <= 9 else str(chr(ord('A')+num-10)) for row in grid for num in row
        ]
    return "".join(result)

def convert_json_to_csv(json_folder, output_csv):
    """Convert all JSON sudoku files to CSV format"""
    json_files = sorted(Path(json_folder).glob('*.json'))
    
    with open(output_csv, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['Sudoku', 'solution'])  # Header        
        for json_file in json_files:
            try:
                with open(json_file, 'r') as f:
                    data = json.load(f)
                puzzle_string = grid_to_string(data['grid'])                
                writer.writerow([puzzle_string, ""])
                print(f"Converted: {json_file.name}")
            except Exception as e:
                print(f"Error processing {json_file.name}: {e}")

if __name__ == "__main__":
    convert_json_to_csv(".", "25x25Dataset.csv")
