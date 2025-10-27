
import sys
sys.path.append("/mnt/storage/avqa/workspace/")

import torch
from transformers import  Qwen2_5_VLForConditionalGeneration, AutoProcessor, Qwen2VLForConditionalGeneration
import json
import os
from tqdm import tqdm
import glob
from PIL import Image
import numpy as np
from qwen_vl_utils import process_vision_info
import random
import ast
import librosa
import spacy
import gc, re


from emnlp.Extract_Caption.utils import clean_caption_text


def main(args):
    
    print("MODEL_NAME: ", args.model_name)
    if args.model_name.split("/")[-1].split("-")[0] == "Qwen2.5":
        video_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            args.model_name,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            device_map=args.device,
        )
    else:
        video_model = Qwen2VLForConditionalGeneration.from_pretrained(
            args.model_name,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            device_map=args.device,
        )
    video_processor = AutoProcessor.from_pretrained(args.model_name)
    video_model = torch.compile(video_model)

    video_model.tie_weights()

    video_model.eval()
    print("Models and processors loaded.")

    if args.data_type == "MUSIC-AVQA":
        with open("MUSIC-AVQA/json/avqa-test_cap.json", 'r') as f:
            data = json.load(f)
    elif args.data_type == "AVQA":
        with open("AVQA/val_qa_new.json", 'r') as f:
            data = json.load(f)
    elif args.data_type == "AVSD":
        with open("AVSD/avsd_mc_val.json", 'r') as f:
            data = json.load(f)
    elif args.data_type == "TVQA":
        with open("TVQA/tvqa_new_val.json", 'r') as f:
            data = json.load(f)
    else: 
        raise ValueError(f"Invalid data type: {args.data_type}")
    
    frame_dir = f"{args.data_type}/frames"
    frame_interval = args.frame_interval
    
    results = []
    
    nlp = spacy.load("en_core_web_sm")
    for idx, sample in tqdm(enumerate(data), desc="Generating Video Captions", ascii=" ="):

        if args.data_type == "MUSIC-AVQA":
            question = sample['question']
            video_id = sample['video_id']
        elif args.data_type == "AVQA":
            question = sample['question_text']
            video_id = sample['video_name'][:-7] #* remove '_000000'
        elif args.data_type == "AVSD":
            question = sample['question_content']
            video_id = sample['video_name']
        elif args.data_type == "TVQA":
            question = sample['question']
            video_id = sample['video_name']
            
        doc_question = nlp(question)
        question_noun_chunks = [chunk.lemma_.lower() for chunk in doc_question if chunk.pos_ in ["NOUN", "ADJ"] and chunk.text.lower() not in ["video", "audio"]]

        instruction = f"""
        Focusing on the Keywords, please describe the video in detail.
        Keywords: {question_noun_chunks}
        """

        image_files = sorted(glob.glob(os.path.join(frame_dir, video_id, '*.jpg')))
        if len(image_files) == 0:
            print(f"No image files found for video {video_id}")
            sample['video_caption'] = " "
            results.append(sample)
            continue
        input_image_files = image_files[::frame_interval]

        vid_message = [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": input_image_files},
                    {"type": "text", "text": instruction},
                ],
            }
        ]   
        
        texts_template = video_processor.apply_chat_template(vid_message, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs, video_kwargs = process_vision_info(vid_message, return_video_kwargs=True) 
        vid_inputs = video_processor(
            text=[texts_template],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
            **video_kwargs,
        )
        
        vid_inputs = vid_inputs.to(args.device)
        
        max_retries = 3
        retry_count = 0
        while retry_count < max_retries:
            with torch.no_grad(), torch.autocast(device_type=args.device, dtype=torch.bfloat16):
                outputs = video_model.generate(
                    **vid_inputs,
                    max_new_tokens = 80,
                    do_sample = True
                )
            output_ids = outputs[:, vid_inputs['input_ids'].size(1):]

            generated_text = video_processor.batch_decode(output_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            if isinstance(generated_text, list): 
                sample['video_caption'] = clean_caption_text(generated_text[0])
            else:
                sample['video_caption'] = clean_caption_text(generated_text)
            
            if sample['video_caption'].strip(): #* 빈 문자열이 아닌 경우
                break
            retry_count += 1
        if idx == 0:
            print(generated_text)

        results.append(sample)
    
    #* Save File Name
    model_name = args.model_name.split("/")[-1]
    save_file_name = f"Caption_data/{args.data_type}/Video_caption/{model_name}.json"
    os.makedirs(os.path.dirname(save_file_name), exist_ok=True)
    with open(save_file_name, 'w') as f:
        json.dump(results, f, indent=4)
    print("ALL FILE SAVED: ", save_file_name)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate video captions for videos.")
    parser.add_argument("--model_name", type=str, choices=["Qwen/Qwen2.5-VL-7B-Instruct", "Qwen/Qwen2.5-VL-3B-Instruct"])
    parser.add_argument("--data_type", type=str, choices=["MUSIC-AVQA", "AVQA", "AVSD", "TVQA"])
    parser.add_argument("--device", type=str, default="cuda:4")
    parser.add_argument("--frame_interval", type=int, default=2)
    args = parser.parse_args()
    
    main(args)