from flask import Flask, render_template, request, jsonify, session
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
import re
import torch
import secrets

app = Flask(__name__)
app.secret_key = secrets.token_hex(16)  # 세션용 비밀키

# 진행 상황 저장용 딕셔너리
progress_status = {}

# 한국어 요약 모델 로드
# 추천 모델 (품질 우선): "lcw99/t5-large-korean-text-summary"
# 추천 모델 (속도 우선): "eenzeenee/t5-base-korean-summarization"
# 현재 모델 (균형): "gogamza/kobart-summarization"
MODEL_NAME = "gogamza/kobart-summarization"  # 여기를 변경하세요



# GPU 사용방법 -- 
# 1. python 버전 3.11 종류 설치(설치할때 환경변수 체크)
# 1-2. CUDA 12.1 버전 설치(환경변수 체크)
# 2. 설치한 파이썬 버전에서 venv 가상환경 생성
# 3. 가상환경 활성화 myenv\Scripts\activate
# 4. CUDA 12.1 버전의 PyTorch를 설치 
#     --> pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121 --no-cache-dir
# 가상환경 활성화 상태에서 나머지 라이브러리 설치
# pip install transformers flask
# pip install sentencepiece
# 5. app.py 실행 --> python app.py

# GPU 사용 가능 여부 확인 및 상세 정보 출력
print("=" * 50)
print("GPU 상태 확인")
print("=" * 50)
print(f"PyTorch 버전: {torch.__version__}")
print(f"CUDA 사용 가능: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA 버전: {torch.version.cuda}")
    print(f"사용 가능한 GPU 수: {torch.cuda.device_count()}")
    print(f"현재 GPU: {torch.cuda.get_device_name(0)}")
    device = 0
else:
    print("⚠️ CUDA를 사용할 수 없습니다. CPU 모드로 실행됩니다.")
    print("GPU를 사용하려면:")
    print("1. NVIDIA GPU 드라이버 설치 확인")
    print("2. pip install torch --index-url https://download.pytorch.org/whl/cu118")
    device = -1

print(f"사용 디바이스: {'GPU' if device == 0 else 'CPU'}")
print("=" * 50)

try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    
    # GPU가 있으면 모델을 GPU로 이동
    if device == 0:
        model = model.to('cuda')
    
    summarizer = pipeline(
        "summarization",
        model=model,
        tokenizer=tokenizer,
        device=device  # GPU 사용 설정
    )
    print("모델 로드 완료!")
except Exception as e:
    print(f"모델 로드 실패: {e}")
    summarizer = None

def clean_text(text):
    """기본적인 텍스트 정제"""
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\w\s가-힣.,!?]', '', text)
    return text.strip()

def split_text_into_chunks(text, max_tokens=512):
    """텍스트를 적절한 크기로 분할"""
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks = []
    current_chunk = []
    current_length = 0
    
    for sentence in sentences:
        # 현재 문장의 토큰 수 계산
        sentence_tokens = len(tokenizer.encode(sentence))
        
        # 현재 청크에 추가했을 때 max_tokens를 초과하면 새 청크 시작
        if current_length + sentence_tokens > max_tokens and current_chunk:
            chunks.append(' '.join(current_chunk))
            current_chunk = [sentence]
            current_length = sentence_tokens
        else:
            current_chunk.append(sentence)
            current_length += sentence_tokens
    
    # 마지막 청크 추가
    if current_chunk:
        chunks.append(' '.join(current_chunk))
    
    return chunks

def remove_repetition(text):
    """중복된 구절 제거"""
    sentences = text.split('.')
    unique_sentences = []
    seen = set()
    
    for sentence in sentences:
        sentence = sentence.strip()
        if sentence and sentence not in seen:
            unique_sentences.append(sentence)
            seen.add(sentence)
    
    return '. '.join(unique_sentences) + '.' if unique_sentences else text

def post_process_summary(text):
    """요약 결과 후처리 - 오류 패턴 수정"""
    # 일반적인 오타 패턴 수정
    corrections = {
        '줄이기는커녕': '줄이기는 커녕',
        '늘리기는커녕': '늘리기는 커녕',
        '하기는커녕': '하기는 커녕',
        '되기는커녕': '되기는 커녕',
        '인만큼': '이니만큼',
        '손실성과': '수익성과',
        '달성될수': '달성될 수',
        '있다는것은': '있다는 것은',
        '말했지만': '했지만',
    }
    
    for wrong, correct in corrections.items():
        text = text.replace(wrong, correct)
    
    # 중복 표현 정리 (예: "하겠다고 했지만")
    text = re.sub(r'(하겠다고)\s*(했지만)', r'\2', text)
    
    # 연속된 같은 단어 제거 (예: "국민연금의 국민연금의")
    text = re.sub(r'\b(\S+)\s+\1\b', r'\1', text)
    
    # 띄어쓰기 정리
    text = re.sub(r'\s+', ' ', text)
    
    return text.strip()

def summarize_long_text(text, max_input_tokens=900, task_id=None):
    """긴 텍스트를 처리하는 2단계 요약"""
    def update_progress(percent, message):
        """진행 상황 업데이트"""
        if task_id:
            progress_status[task_id] = {'percent': percent, 'message': message}
    
    # 입력 텍스트의 토큰 수 확인
    update_progress(10, '텍스트 분석 중...')
    input_tokens = len(tokenizer.encode(text))
    
    # 1024 토큰 이하면 바로 요약
    if input_tokens <= max_input_tokens:
        try:
            update_progress(30, '요약 생성 중...')
            summary = summarizer(
                text,
                max_length=512,
                min_length=150,
                do_sample=False,
                # 반복 방지 파라미터 (더 강화)
                no_repeat_ngram_size=4,  # 3 → 4 (더 긴 구절 반복 방지)
                repetition_penalty=2.5,  # 2.0 → 2.5 (더 강한 패널티)
                length_penalty=1.2,      # 1.0 → 1.2 (더 긴 문장 선호)
                num_beams=3,             # 2 → 3 (품질 향상)
                early_stopping=True,
                # 특정 토큰 생성 억제 (어미 토큰들)
                bad_words_ids=None  # KoBART는 이 기능 제한적
            )[0]['summary_text']
            
            update_progress(80, '후처리 중...')
            # 후처리: 혹시 남은 반복 제거
            summary = remove_repetition(summary)
            summary = post_process_summary(summary)
            
            # 추가 정제: 여전히 문제가 있으면 다시 정리
            if re.search(r'\.\s+(한다|했다|이다|있다|었다)\.\s+(한다|했다|이다|있다)', summary):
                summary = post_process_summary(summary)
            
            update_progress(100, '완료!')
            return summary, False
        except Exception as e:
            raise Exception(f"요약 실패: {str(e)}")
    
    # 1024 토큰 초과: 2단계 요약 수행
    print(f"긴 텍스트 감지 ({input_tokens} 토큰). 2단계 요약을 수행합니다.")
    update_progress(20, '텍스트 분할 중...')
    
    # 1단계: 텍스트를 청크로 분할하여 각각 요약
    chunks = split_text_into_chunks(text, max_tokens=512)
    chunk_summaries = []
    
    total_chunks = len(chunks)
    for i, chunk in enumerate(chunks):
        try:
            progress = 30 + (40 * (i + 1) / total_chunks)
            update_progress(int(progress), f'청크 {i+1}/{total_chunks} 요약 중...')
            
            summary = summarizer(
                chunk,
                max_length=256,
                min_length=100,
                do_sample=False,
                no_repeat_ngram_size=4,  # 3 → 4
                repetition_penalty=2.5,  # 2.0 → 2.5
                length_penalty=1.2,      # 1.0 → 1.2
                num_beams=3,             # 2 → 3
                early_stopping=True
            )[0]['summary_text']
            
            # 청크 요약도 반복 제거
            summary = remove_repetition(summary)
            summary = post_process_summary(summary)
            chunk_summaries.append(summary)
            print(f"청크 {i+1}/{len(chunks)} 요약 완료")
        except Exception as e:
            print(f"청크 {i+1} 요약 실패: {e}")
            continue
    
    # 2단계: 청크 요약들을 합쳐서 최종 요약
    update_progress(75, '최종 요약 생성 중...')
    combined_summary = ' '.join(chunk_summaries)
    
    # 합친 요약이 여전히 길면 다시 요약
    combined_tokens = len(tokenizer.encode(combined_summary))
    if combined_tokens > max_input_tokens:
        final_summary = summarizer(
            combined_summary,
            max_length=512,
            min_length=150,
            do_sample=False,
            no_repeat_ngram_size=4,  # 3 → 4
            repetition_penalty=2.5,  # 2.0 → 2.5
            length_penalty=1.2,      # 1.0 → 1.2
            num_beams=3,             # 2 → 3
            early_stopping=True
        )[0]['summary_text']
    else:
        final_summary = combined_summary
    
    update_progress(90, '후처리 중...')
    # 최종 반복 제거 및 후처리 (2번 실행)
    final_summary = remove_repetition(final_summary)
    final_summary = post_process_summary(final_summary)
    final_summary = post_process_summary(final_summary)  # 한 번 더!
    
    update_progress(100, '완료!')
    return final_summary, True

@app.route('/progress/<task_id>')
def get_progress(task_id):
    """진행 상황 조회"""
    status = progress_status.get(task_id, {'percent': 0, 'message': '대기 중...'})
    return jsonify(status)

@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    original_text = ""
    error_message = None
    is_long_text = False
    task_id = None
    
    if request.method == 'POST':
        original_text = request.form.get('text', '')
        
        if not original_text.strip():
            error_message = "텍스트를 입력해주세요."
            return render_template('index.html', 
                                 result=result, 
                                 original_text=original_text,
                                 error=error_message,
                                 is_long=is_long_text)
        
        # 고유한 작업 ID 생성
        task_id = secrets.token_hex(8)
        progress_status[task_id] = {'percent': 0, 'message': '시작 중...'}
        
        # 텍스트 정제
        cleaned_text = clean_text(original_text)
        
        if summarizer:
            try:
                # 긴 텍스트 처리 포함 요약
                result, is_long_text = summarize_long_text(cleaned_text, task_id=task_id)
                
                # 완료 후 진행 상황 삭제
                if task_id in progress_status:
                    del progress_status[task_id]
                
            except Exception as e:
                error_message = f"요약 중 오류 발생: {str(e)}"
                print(f"Error details: {e}")
                if task_id in progress_status:
                    del progress_status[task_id]
        else:
            error_message = "요약 모델이 로드되지 않았습니다."
    
    return render_template('index.html', 
                         result=result, 
                         original_text=original_text,
                         error=error_message,
                         is_long=is_long_text,
                         task_id=task_id)

if __name__ == "__main__":
    app.run(debug=True)