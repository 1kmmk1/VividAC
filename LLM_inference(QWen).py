from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import json
import os
import re
from tqdm import tqdm
import numpy as np
import ast
import pandas as pd
from utils import check_N_save, clean_caption_text
import argparse
import gc
import nltk
nltk.download('wordnet')

def main(args):
    
    print("Initializing model....")
    model_name = "Qwen/Qwen2.5-7B-Instruct"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map='auto'
    )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.pad_token_id
    
    #*#Load Caption Data###################################################
    audio_caption_path = f"{args.data_type}/Audio_caption/{args.audio_cap}.json"
    v2a_caption_path = f"{args.data_type}/Bridge_caption/{args.audio_cap}/{args.video_cap}.json"
    video_caption_path = f"{args.data_type}/Video_caption/{args.video_cap}.json"

    with open(audio_caption_path, "r") as f:
        audio_caption_data = json.load(f)

    with open(video_caption_path, "r") as f:
        video_caption_data = json.load(f)  
    
    with open(v2a_caption_path, "r") as f:
        v2a_caption_data = json.load(f)
        
    #*########################################################
    #* Inference
    if args.data_type == "MUSIC-AVQA":
        with open("MUSIC-AVQA/json/avqa-test_cap_sub_sub.json", "r") as f:
            data = json.load(f)
        audio_caption_dict = {item['question_id']: item['audio_caption'] for item in audio_caption_data}
        v2a_caption_dict = {item['question_id']: item['audio_caption'] for item in v2a_caption_data}
        video_caption_dict = {item['question_id']: item['video_caption'] for item in video_caption_data}

    elif args.data_type == "AVQA":
        with open("AVQA/val_qa_new.json", "r") as f:
            data = json.load(f)
    
        audio_caption_dict = {item['id']: item['audio_caption'] for item in audio_caption_data}
        v2a_caption_dict = {item['id']: item['audio_caption'] for item in v2a_caption_data}
        video_caption_dict = {item['id']: item['video_caption'] for item in video_caption_data}
    
    elif args.data_type == "AVSD":
        with open("AVSD/avsd_mc_val.json", "r") as f:
            data = json.load(f)
        audio_caption_dict = {item['id']: item['audio_caption'] for item in audio_caption_data}
        v2a_caption_dict = {item['id']: item['audio_caption'] for item in v2a_caption_data}
        video_caption_dict = {item['id']: item['video_caption'] for item in video_caption_data}
    
    elif args.data_type == "TVQA":
        with open("TVQA/tvqa_new_val.json", "r") as f:
            data = json.load(f)
        audio_caption_dict = {item['id']: item['audio_caption'] for item in audio_caption_data}
        v2a_caption_dict = {item['id']: item['audio_caption'] for item in v2a_caption_data}
        video_caption_dict = {item['id']: item['video_caption'] for item in video_caption_data}
    
    results = []
    print("Start Inference...")
    
    batch_size = args.batch_size 
    tokenizer.padding_side = "left"
    for i in tqdm(range(0, len(data), batch_size), desc="Qwen2.5_7B Inference", ascii=" ="): # tqdm 설명도 모델에 맞게 변경
        batch_data = data[i:i+batch_size]
        
        # --- 단일 단계 추론을 위한 메시지 준비 ---
        batch_inference_messages = []

        for sample in batch_data:
            if args.data_type == "MUSIC-AVQA":
                question_id = sample['question_id']
                original_question_text = sample['question'] 
                question_for_model = "Question: " + original_question_text
            elif args.data_type == "AVQA":
                question_id = sample['id']
                original_question_text = sample['question_text'] 
                options_ans = sample['multi_choice']
                option_text_ans = "A. " + options_ans[0] + "\n" + "B. " + options_ans[1] + "\n" + "C. " + options_ans[2] + "\n" + "D. " + options_ans[3] + "\n"
                question_for_model = "Question: " + original_question_text + "\n" + option_text_ans + "Answer with the option\'s letter from the given choices directly."
            elif args.data_type == "AVSD":
                question_id = sample['id']
                original_question_text = sample['question_content'] 
                options_ans = sample['multi_choice']
                option_text_ans = "A. " + options_ans[0] + "\n" + "B. " + options_ans[1] + "\n" + "C. " + options_ans[2] + "\n" + "D. " + options_ans[3] + "\n"
                question_for_model = "Question: " + original_question_text + "\n" + option_text_ans + "Answer with the option\'s letter from the given choices directly."
            elif args.data_type == "TVQA":
                question_id = sample['id']
                original_question_text = sample['question_text'] 
                options_ans = sample['multi_choice']
                option_text_ans = "A. " + options_ans[0] + "\n" + "B. " + options_ans[1] + "\n" + "C. " + options_ans[2] + "\n" + "D. " + options_ans[3] + "\n"
                question_for_model = "Question: " + original_question_text + "\n" + option_text_ans + "Answer with the option\'s letter from the given choices directly."
            else:
                raise ValueError(f"Invalid data type: {args.data_type}")

            if args.use_naive:
                audio_caption = audio_caption_dict[question_id]
            else:
                audio_caption = v2a_caption_dict[question_id]
                
            if isinstance(audio_caption, list):
                audio_caption = audio_caption[0] + " and " + audio_caption[1]
            video_caption = video_caption_dict[question_id]

            system_content = "Based on the provided context (audio and video descriptions), answer the question directly."
            user_content = f"""
            Audio Description: {audio_caption}
            Video Description: {video_caption}

            {question_for_model}?
            """

            inference_messages = [
                {'role': 'system', 'content': system_content},
                {'role': 'user', 'content': user_content}
            ]
            batch_inference_messages.append(inference_messages)

        input_ids = tokenizer.apply_chat_template(
            batch_inference_messages, 
            add_generation_prompt=True, 
            return_tensors="pt", 
            padding=True,
        ).to(model.device)
        
        outputs = model.generate(
            input_ids,
            max_new_tokens=30,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id
        )
        
        for j, sample in enumerate(batch_data):
            response_ids = outputs[j][input_ids[j].shape[-1]:]
            full_response = tokenizer.decode(response_ids, skip_special_tokens=True).strip()
            
            answer = full_response 
            delimiter = "### Final Answer:"
            if delimiter in full_response:
                parts = full_response.split(delimiter, 1)
                answer_part = parts[-1].strip()
                if answer_part: 
                    answer = answer_part
            else: # 구분자 없는 경우, 기존 후처리 방식 유지 또는 제거
                answer = answer.replace("Answer:", "").replace("Summary:", "").strip() 
            
            sample['generated_sentence'] = answer
            
        results.extend(batch_data)

        gc.collect()
        torch.cuda.empty_cache()
    
    model_folder_name = "qwen2_5"
    if args.use_naive:
        save_folder = f'{args.data_type}/LLM/{model_folder_name}/{args.video_cap}/{args.audio_cap}/naive_captions.json'.strip()
    else:
        save_folder = f'{args.data_type}/LLM/{model_folder_name}/{args.video_cap}/{args.audio_cap}/v2a_captions.json'.strip()
    
    check_N_save(result=results, save_failure=True, save_folder=save_folder, data_type=args.data_type)    
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_type", type=str, default="MUSIC-AVQA", choices=['MUSIC-AVQA', 'AVQA', 'AVSD', 'TVQA'])
    parser.add_argument("--audio_cap", type=str, default="Qwen2-Audio-7B", help="Name of the audio caption model or file.")
    parser.add_argument("--video_cap", type=str, default="V_Qwen2.5-VL-3B-Instruct", help="Name of the video caption model or file.")
    parser.add_argument("--use_naive", action="store_true", help="Use naive audio captions instead of V2A (bridge) captions.")
    parser.add_argument("--device", type=str, default="cuda:7", help="Device to run the model on (e.g., 'cuda:0', 'cpu').")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size for inference.")
    
    args = parser.parse_args()
    main(args)