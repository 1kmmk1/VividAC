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
    
    clip_model, _, clip_preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained='laion2b_s34b_b79k')
    clip_tokenizer = open_clip.get_tokenizer('ViT-B-32')
    clip_model.eval()
    
    clip_model = clip_model.to('cuda:6')

    if args.data_type == "MUSIC-AVQA":
        with open("avqa-test_cap.json", 'r') as f:
            data = json.load(f)
    elif args.data_type == "AVQA":
        with open("val_qa_new.json", 'r') as f:
            data = json.load(f)
    
    #* Load Video Caption Data
    with open(f"{args.data_type}/Audio_caption/Qwen2-Audio-7B-Instruct.json", 'r') as f:
        audio_caption_data = json.load(f)


    result_list = []
    nlp = spacy.load("en_core_web_sm")
    for sample in tqdm(audio_caption_data, position=0, ascii= " =", desc="Generating Audio Captions"):

        if args.data_type == "MUSIC-AVQA":
            question = sample['question']
            q_id = sample['question_id']
            
        elif args.data_type == "AVQA":
            question = sample['question_text']
            q_id = sample['id']

        #* Bridging VLM and ALM with keywords
        doc_question = nlp(question)
        question_noun_chunks = ["This is " + chunk.lemma_.lower() for chunk in doc_question if chunk.pos_  == "NOUN" and chunk.text.lower() not in ["video", "audio"]]
        
        audio_caption = sample['audio_caption']
        if isinstance(audio_caption, list):
            audio_caption = audio_caption[0]
        doc_caption = nlp(audio_caption)
        video_noun_chunks_all = ["This is " + chunk.lemma_.lower() for chunk in doc_caption if chunk.pos_  == "NOUN" and chunk.text.lower() not in ["video", "audio"]]
        
        question_keywords = question_noun_chunks # 질문 키워드는 모든 추출된 명사구
        filtered_video_keywords = []
        K = 0.7  # 유사도 임계값 (사용자 조정 가능)
        if question_keywords and video_noun_chunks_all:
            question_keywords_tokens = clip_tokenizer(question_keywords).to('cuda:6')
            video_chunks_tokens = clip_tokenizer(video_noun_chunks_all).to('cuda:6')
            
            with torch.no_grad():
                question_keyword_features = clip_model.encode_text(question_keywords_tokens).to('cuda:6')
                video_chunk_features = clip_model.encode_text(video_chunks_tokens).to('cuda:6')

                question_keyword_features /= question_keyword_features.norm(dim=-1, keepdim=True)
                video_chunk_features /= video_chunk_features.norm(dim=-1, keepdim=True)
                
                word_by_word_similarity = torch.matmul(question_keyword_features, video_chunk_features.T)
                for i, q_chunk_text in enumerate(question_keywords):
                    for j, v_chunk_text in enumerate(video_noun_chunks_all):
                        if q_chunk_text == v_chunk_text:
                            word_by_word_similarity[i, j] = -1.0 # 또는 0.0 등 다른 값으로 설정
                            
                if word_by_word_similarity.numel() > 0: # 유사도 행렬이 비어있지 않은 경우
                    for j, v_chunk_text in enumerate(video_noun_chunks_all):
                        if word_by_word_similarity.shape[0] > 0: # 질문 키워드가 있는 경우
                            max_similarity_for_v_chunk = torch.max(word_by_word_similarity[:, j])
                            if max_similarity_for_v_chunk >= K:
                                filtered_video_keywords.append(v_chunk_text)
        q_keywords = [sentence.replace("This is ", "") for sentence in question_keywords]
        v_keywords = [sentence.replace("This is ", "") for sentence in filtered_video_keywords]
        combined_keywords_list = list(set(q_keywords + v_keywords))
        keywords = ", ".join(combined_keywords_list)
        sample['keywords'] = combined_keywords_list
        result_list.append(sample)
        
    with open(f"{args.data_type}/Audio_caption/Qwen2-Audio-7B-Instruct2.json", 'w') as f:
        json.dump(result_list, f, indent=4)

        
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_type", type=str, default="MUSIC-AVQA", choices=["MUSIC-AVQA", "AVQA"])
    # parser.add_argument("--video_cap", type=str, default="VideoChat-R1-7B",
    #                     choices=['InternVL2_5-8B', 'Qwen2.5-VL-3B-Instruct', 'Qwen2.5-VL-7B-Instruct', 'SmolVLM2-2.2B', 'VideoChat-R1-7B', 'SmolVLM2-500M'])
    args = parser.parse_args()
    main(args)