# CPU version

1. Install Python 3.10.
2. Create venv:
   py -3.10 -m venv .venv
3. Activate:
   .venv\Scripts\activate.bat
4. Install:
   python -m pip install -r requirements.txt
5. Run:
   python finetune_qwen.py --data_path Chat_Data_for_assessment_of_applicants.json

Note: Training on CPU is slow. This version uses Qwen2.5-0.5B instead of 7B.
