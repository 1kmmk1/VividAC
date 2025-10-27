import sys
sys.path.append("/mnt/storage/avqa/workspace/")
from io import BytesIO
from urllib.request import urlopen
import librosa
from transformers import Qwen2AudioForConditionalGeneration, AutoProcessor
from tqdm import tqdm
import json
import torch
import glob, os
import gc
import argparse
import spacy
import open_clip

from emnlp.Extract_Caption.utils import clean_caption_text


def main(args):
    print("Initializing Models...")
    processor = AutoProcessor.from_pretrained("Qwen/Qwen2-Audio-7B-Instruct")
    model = Qwen2AudioForConditionalGeneration.from_pretrained("Qwen/Qwen2-Audio-7B-Instruct", device_map='auto')
    model = torch.compile(model)
    
    model.eval()
    
    #* Load Video Caption Data
    with open(f"{args.data_type}/{args.video_cap}.json", 'r') as f:
        data = json.load(f)

        
    if args.data_type == "MUSIC-AVQA":
        audio_dir = f'{args.data_type}/audio_seg'
    elif args.data_type == "AVQA":
        audio_dir = f'{args.data_type}/audios'
    elif args.data_type == "AVSD":
        audio_dir = f'{args.data_type}/audios'
        
    result_list = []
    nlp = spacy.load("en_core_web_sm")
    for sample in tqdm(data, position=0, ascii= " =", desc="Generating Audio Captions"):

        if args.data_type == "MUSIC-AVQA":
            audio_id = sample['video_id']
            question = sample['question']
            q_id = sample['question_id']
            
            audio_files = sorted(glob.glob(os.path.join(audio_dir, audio_id, "*.wav")))

        elif args.data_type == "AVQA":
            audio_id = sample['video_name'][:-7]
            question = sample['question_text']
            q_id = sample['id']
            audio_files = [os.path.join(audio_dir, audio_id + ".wav")]
        elif args.data_type == "AVSD":
            audio_id = sample['video_name']
            question = sample['question_content']
            q_id = sample['id']
            audio_files = [os.path.join(audio_dir, audio_id + ".wav")]

        try:
            video_caption = sample['video_caption']
        except:
            video_caption = sample['caption']

        if isinstance(video_caption, list):
            video_caption = video_caption[0]


        keywords = ", ".join(sample['keywords'])  
        

        our_conversations = [
                    [
                    {"role": "user", "content": [
                        {"type": "audio", "audio_url": audio_files[0]},
                    {"type": "text", "text": f"{video_caption}\nProvide a detailed description of the sound according to the Keywords: {keywords}."},
                ]},
                ],
            ]

                
        text = [processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False) for conversation in our_conversations]

        audios = []
        for conversation in our_conversations:
            for message in conversation:
                if isinstance(message["content"], list):
                    for ele in message["content"]:
                        if ele["type"] == "audio":
                            audios.append(
                                librosa.load(
                                    ele['audio_url'], 
                                    sr=processor.feature_extractor.sampling_rate)[0])
        
        inputs = processor(text=text, audio=audios, return_tensors="pt", padding=True, sampling_rate = processor.feature_extractor.sampling_rate)
        inputs = inputs.to(args.device)

        max_retries = 3
        retry_count = 0
        while retry_count < max_retries:
            with torch.no_grad(), torch.autocast(device_type=args.device, dtype=torch.bfloat16):
                generate_ids = model.generate(**inputs,
                                            max_new_tokens=100,
                                            do_sample=True)
            generate_ids = generate_ids[:, inputs.input_ids.size(1):]

            caption = processor.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

            if isinstance(caption, list):
                if len(caption) == 2:
                    sample['audio_caption'] = clean_caption_text("First 30 seconds: " + caption[0] + "\nLast 30 seconds: " + caption[1])
                    if caption[0].strip() and caption[1].strip(): #* 빈 문자열이 아닌 경우
                        break
                else:
                    sample['audio_caption'] = clean_caption_text(caption[0])
                    if caption[0].strip(): #* 빈 문자열이 아닌 경우
                        break
            else:
                sample['audio_caption'] = clean_caption_text(caption)
                if caption.strip(): #* 빈 문자열이 아닌 경우
                    break
            retry_count += 1
        result_list.append(sample)
        
        gc.collect()
        torch.cuda.empty_cache()

    save_name = f"/mnt/storage/avqa/workspace/Caption_data/{args.data_type}/Bridge_caption/Qwen2-Audio-7B-Instruct/{args.video_cap}.json"
    os.makedirs(os.path.dirname(save_name), exist_ok=True)
    with open(save_name, 'w') as f:
        json.dump(result_list, f, indent=4)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_type", type=str, default="MUSIC-AVQA", choices=["MUSIC-AVQA", "AVQA", "AVSD", "TVQA"])
    parser.add_argument("--device", type=str, default="cuda:7")
    parser.add_argument("--video_cap", type=str, default="VideoChat-R1-7B")
    args = parser.parse_args()
    main(args)