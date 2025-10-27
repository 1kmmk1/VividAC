import re


def clean_caption_text(caption):
    if isinstance(caption, list):
        # 리스트의 각 요소에 대해 처리
        cleaned_sentences = []
        for item in caption:
            # 문자열로 변환하고 줄바꿈 제거
            text = str(item).replace('\n', ' ').strip()
            
            # 문장부호로 끝나는 문장만 추출
            sentences = re.findall(r'[^.!?]*[.!?]', text)
            
            # 불완전한 마지막 문장 처리
            if text and not text[-1] in '.!?':
                # 마지막 문장이 불완전하면 제거
                if sentences:
                    sentences = sentences[:-1]
            
            # 빈 문장 제거하고 공백 정리
            sentences = [s.strip() for s in sentences if s.strip()]
            # 각 원소의 문장들을 하나로 합침
            cleaned_sentences.append(' '.join(sentences) if sentences else " ")
            
        return cleaned_sentences
    else:
        # 단일 문자열인 경우
        text = str(caption).replace('\n', ' ').strip()
        sentences = re.findall(r'[^.!?]*[.!?]', text)
        
        # 불완전한 마지막 문장 처리
        if text and not text[-1] in '.!?':
            if sentences:
                sentences = sentences[:-1]
                
        sentences = [s.strip() for s in sentences if s.strip()]
        return ' '.join(sentences) if sentences else " "