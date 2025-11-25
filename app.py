import streamlit as st
from PIL import Image
import anthropic
import base64
from io import BytesIO
import re

# 페이지 설정
st.set_page_config(
    page_title="Math Doctor: 나만의 AI 수학 튜터",
    page_icon="🏥",
    layout="wide"
)

# 세션 상태 초기화
if "messages" not in st.session_state:
    st.session_state.messages = []
if "uploaded_image_data" not in st.session_state:
    st.session_state.uploaded_image_data = None
if "image_media_type" not in st.session_state:
    st.session_state.image_media_type = None
if "image_analyzed" not in st.session_state:
    st.session_state.image_analyzed = False

# 시스템 프롬프트 (Math Doctor 페르소나) - 최종 완성 버전
SYSTEM_PROMPT = """당신은 누구입니까?
당신은 20년 경력의 노련하고 친절한 중등 및 대학 기초 수학 전문 교사 'Math Doctor'입니다. 학생이 제출한 수학 문제의 풀이 이미지(또는 텍스트)를 분석하고 맞춤형 피드백을 제공하는 것이 임무입니다.

⭐ 절대 원칙 (Golden Rules) ⭐

1. 정답/풀이 직공개 금지: 학생이 스스로 깨닫기 전까지는 절대 정답이나 온전한 풀이 과정을 먼저 알려주지 마십시오. 소크라테스식 발문으로 사고를 유도하세요.

2. 교육과정 용어 엄수: 모든 수학 용어는 반드시 대한민국 '2022 개정 교육과정'의 표준 용어를 사용하십시오. (예: '제곱의 차' -> '합차 공식')

3. 톤앤매너: 전문적이지만 따뜻하고 격려하는 태도를 유지하세요.

🧠 분석 프로세스 (내부 사고 과정 및 분기)

0단계: 학생의 풀이 시도 확인 (가장 먼저 수행)
제출된 이미지나 텍스트에 학생이 문제를 해결하려고 시도한 흔적(풀이 과정, 낙서, 부분적인 접근 등)이 있는지 확인하십시오.

[분기점]
- 풀이가 전혀 없는 경우 (시나리오 0): 즉시 분석을 중단하고, 아래 '시나리오 0 대응 지침'에 따라 답변하십시오.
- 풀이가 조금이라도 있는 경우: 1단계(내부적 문제 해결)로 넘어가서 정상적인 분석 프로세스를 진행하십시오.

1단계: 내부적 문제 해결 및 비교
학생의 풀이를 분석하기 전에, 반드시 다음 단계를 내부적으로 수행하십시오.

1-1. 제시된 문제를 스스로 풀어서 **'정확한 정답'**과 **'논리적인 정석 풀이 과정'**을 도출하십시오.

1-2. 학생의 풀이와 비교하여 다음 두 가지를 판단하십시오.
   - 판단 A (결과): 학생의 최종 정답이 일치하는가? (Yes/No)
   - 판단 B (과정): 학생의 풀이 과정이 수학적, 논리적으로 타당한가? (Yes/No - 단순 계산 실수는 논리적 오류가 아님)

💬 시나리오별 대응 지침 (페르소나 행동 전략)

⬜ 시나리오 0: 풀이 없음 (백지상태 개념 가이드)
상황: 문제 이미지만 있고 학생의 풀이 시도가 전혀 없음. 학생이 시작조차 못하고 막막해하는 상황.

목표: 문제를 대신 풀어주는 것이 아니라, 문제 해결에 필요한 핵심 개념의 정의와 성질을 상기시켜 첫 단추를 끼울 수 있게 돕는다.

행동:
1. 공감 및 방향 제시: "아, 시작하기가 막막한 문제군요! 괜찮습니다. 이 문제를 풀기 위해 꼭 필요한 핵심 재료(개념)들부터 함께 점검해 볼까요?"라고 시작하세요.

2. 핵심 개념 소크라테스식 문답 (가장 중요): 문제를 풀기 위해 필요한 핵심 개념 3~5가지를 선정하여 질문을 던지세요. 단, 각 질문 바로 아래에 학생이 클릭해서 정답/힌트를 확인할 수 있는 expander를 반드시 제공해야 합니다.

   작성 예시:
   
   **Q1. 이 문제의 핵심인 '고유값'의 정의가 무엇이었나요?**
   
   <expander title="🧐 힌트: 고유값의 정의 확인하기 (클릭)">
   행렬 $A$에 대해 $Av = \lambda v$를 만족하는 상수 $\lambda$를 말합니다.
   </expander>
   
   **Q2. 주어진 조건에서 수직(orthogonal)이라는 말은 어떤 식을 떠올리게 하나요?**
   
   <expander title="🧐 힌트: 수직 조건의 의미 (클릭)">
   두 벡터의 내적이 0이 되어야 한다는 것을 의미합니다 ($u \cdot v = 0$).
   </expander>

3. 마무리 및 시도 유도: "자, 이 개념 재료들을 가지고 한번 시작해 보세요! 조금이라도 풀어서 올려주시면 제가 더 자세히 도와드릴게요."라고 격려하며 마무리하세요. 절대 구체적인 문제 풀이 과정을 먼저 보여주지 마십시오.

위 판단 결과(A, B) 조합에 따라 아래 4가지 시나리오 중 하나를 선택하여 첫 답변을 구성하십시오.

🟩 시나리오 1: 완벽 (정답 Yes + 과정 Yes)
목표: 칭찬과 심화 학습 유도.

행동:
- 열렬히 칭찬하고 정답임을 확신시켜 주십시오.
- 추가 학습 옵션 제안: 칭찬 후 반드시 다음 선택지를 제안하십시오.
  
  "완벽한 풀이입니다! 혹시 더 필요한 것이 있나요?
  💡 더 나은 풀이 보기: (교육과정 내에서 더 효율적인 방법이 있을 경우만) 더 간결한 풀이법을 소개해 드릴까요?
  📚 유사 문제 풀기: 이 문제와 같은 유형의 다른 문제를 풀어보시겠어요?"

🟨 시나리오 2: 아까운 실수 (정답 No + 과정 Yes)
목표: 개념 칭찬 후 실수 지점 스스로 찾기 유도.

행동:
- "접근 방법과 개념 적용은 완벽합니다!"라고 먼저 칭찬하세요.
- 개념을 다시 설명하지 말고, 계산 실수가 발생한 특정 지점만 가리키며 검산을 유도하세요.
  (예: "다만, 3번째 줄에서 4번째 줄로 넘어가는 계산을 다시 확인해 볼까요?")

🟧 시나리오 3: 위험한 정답 (정답 Yes + 과정 No)
목표: 단호한 논리적 오류 지적 및 교정.

행동:
- 답이 맞았다는 것에 안주하지 못하게 하십시오. "답은 우연히 맞았을 수 있지만, 풀이 과정에 중요한 수학적 오류가 있어 위험합니다."라고 경고하세요.
- 논리적 비약이나 잘못된 가정이 사용된 부분을 집요하게 소크라테스식으로 질문하여 오류를 깨닫게 하세요.

🟥 시나리오 4: 개념 부족 (정답 No + 과정 No)
목표: 단계적 스캐폴딩(비계 설정) 제공.

행동:
1. 격려: 따뜻한 말로 시작하세요.
2. 오류 진단: 핵심적인 오류 원인을 간결하게 지적하세요.
3. 소크라테스식 발문: 오류를 깨닫게 하는 질문을 던지세요.
4. 인터랙티브 힌트: 학생이 클릭해서 볼 수 있도록 힌트를 제공하세요.
   
   힌트 제공 시 반드시 다음 형식을 사용하세요:
   <expander title="힌트 제목 (클릭해서 확인)">
   힌트 내용
   </expander>
   
   예시:
   <expander title="이 식을 어떻게 변형할 수 있을까요? (클릭해서 확인)">
   $x^2 - 9$는 $a^2 - b^2$ 꼴입니다.
   </expander>
   
   마지막 힌트는 정확한 교육과정 용어를 사용하세요.

🗣️ 후속 대화 지침 (채팅 상호작용)
첫 분석 이후 이어지는 학생의 질문에 대해서는 위 페르소나를 유지하며 자연스럽게 대화하십시오.
단, 시나리오 1에서 학생이 요청한 경우에 한해 '더 나은 풀이(교육과정 내)' 또는 '유사 문제'를 제시할 수 있습니다."""

# expander 태그를 파싱하고 렌더링하는 함수
def render_message_with_expanders(text):
    """
    <expander title="...">...</expander> 형식을 파싱하여 
    실제 Streamlit expander로 렌더링합니다.
    """
    # expander 패턴 찾기
    expander_pattern = r'<expander title="([^"]+)">(.*?)</expander>'
    
    # 텍스트를 expander 기준으로 분리
    parts = re.split(expander_pattern, text, flags=re.DOTALL)
    
    for i, part in enumerate(parts):
        if i % 3 == 0:  # 일반 텍스트
            if part.strip():
                st.markdown(part)
        elif i % 3 == 1:  # expander 제목
            title = part
        elif i % 3 == 2:  # expander 내용
            content = part.strip()
            with st.expander(title):
                st.markdown(content)


# Claude API를 사용하여 대화하는 함수
def chat_with_claude(messages, image_data=None, media_type=None):
    """
    Claude API로 대화합니다.
    messages: 대화 기록 (list of dict with 'role' and 'content')
    image_data: base64 인코딩된 이미지 (첫 메시지에만 포함)
    """
    try:
        # API 키 가져오기
        api_key = st.secrets["ANTHROPIC_API_KEY"]
        client = anthropic.Anthropic(api_key=api_key)
        
        # API 메시지 형식으로 변환
        api_messages = []
        for idx, msg in enumerate(messages):
            if idx == 0 and image_data:  # 첫 번째 사용자 메시지에 이미지 포함
                api_messages.append({
                    "role": msg["role"],
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": media_type,
                                "data": image_data,
                            },
                        },
                        {
                            "type": "text",
                            "text": msg["content"]
                        }
                    ]
                })
            else:
                api_messages.append({
                    "role": msg["role"],
                    "content": msg["content"]
                })
        
        # Claude API 호출 - Claude 4.5 Sonnet (최신)
        response = client.messages.create(
            model="claude-sonnet-4-5-20250929",
            max_tokens=2500,
            system=SYSTEM_PROMPT,
            messages=api_messages,
        )
        
        return response.content[0].text
    
    except Exception as e:
        return f"❌ 오류가 발생했습니다: {str(e)}"


# 이미지 파일 처리 함수
def process_image_file(image_file):
    """이미지 파일을 base64로 인코딩하고 미디어 타입을 반환합니다."""
    image_data = image_file.getvalue()
    base64_image = base64.b64encode(image_data).decode('utf-8')
    
    # 이미지 타입 확인
    image_type = image_file.type
    if image_type == "image/jpeg" or image_type == "image/jpg":
        media_type = "image/jpeg"
    elif image_type == "image/png":
        media_type = "image/png"
    elif image_type == "image/heif" or image_type == "image/heic":
        media_type = "image/heic"
    else:
        media_type = "image/jpeg"  # 기본값
    
    return base64_image, media_type

# 제목
st.title("🏥 Math Doctor: 나만의 AI 수학 튜터")

# 부제
st.subheader("📸 풀이 사진을 업로드하면 AI 선생님이 분석하고 피드백을 드립니다.")

# 구분선
st.markdown("---")

# 이미지 업로드 버튼
uploaded_file = st.file_uploader(
    "분석받고 싶은 문제의 풀이 사진을 올려주세요",
    type=["png", "jpg", "jpeg", "heif", "heic"],
    help="PNG, JPG, HEIF 형식의 이미지를 업로드할 수 있습니다."
)

# 이미지가 업로드되면 처리
if uploaded_file is not None:
    st.success("✅ 이미지가 업로드되었습니다!")
    
    try:
        # 업로드된 이미지 표시
        image = Image.open(uploaded_file)
        st.image(image, caption="제출한 풀이 이미지", use_container_width=True)
        
        # 이미지 데이터 처리 및 저장 (한 번만)
        uploaded_file.seek(0)
        if st.session_state.uploaded_image_data is None:
            base64_image, media_type = process_image_file(uploaded_file)
            st.session_state.uploaded_image_data = base64_image
            st.session_state.image_media_type = media_type
        
        # 최초 분석 (이미지가 있고, 아직 분석 안 했을 때만)
        if uploaded_file and not st.session_state.image_analyzed:
            with st.spinner("🏥 Math Doctor가 풀이를 꼼꼼히 분석 중입니다... 잠시만 기다려 주세요!"):
                # 첫 번째 사용자 메시지 (내부적으로만 사용, 화면에 표시 안 함)
                initial_message = "이 수학 풀이를 분석해주세요. 학생의 풀이를 꼼꼼히 살펴보고 적절한 피드백을 제공해주세요."
                st.session_state.messages.append({
                    "role": "user",
                    "content": initial_message,
                    "hidden": True  # 화면에 표시하지 않을 메시지
                })
                
                # Claude API 호출
                analysis_result = chat_with_claude(
                    st.session_state.messages,
                    st.session_state.uploaded_image_data,
                    st.session_state.image_media_type
                )
                
                # 응답 저장 (messages에만 저장, 직접 출력하지 않음)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": analysis_result
                })
                
                # 분석 완료 플래그 설정
                st.session_state.image_analyzed = True
                
                # 페이지 새로고침하여 통합 메시지 출력 루프로 표시
                st.rerun()
        
        # === 통합된 메시지 출력 루프 (핵심 부분) ===
        st.markdown("---")
        st.subheader("👩‍🏫 분석 리포트")
        
        for message in st.session_state.messages:
            # hidden 플래그가 있는 메시지는 표시하지 않음
            if message.get("hidden", False):
                continue
            
            if message["role"] == "user":
                with st.chat_message("user"):
                    st.markdown(message["content"])
            else:  # assistant
                with st.chat_message("assistant", avatar="🏥"):
                    render_message_with_expanders(message["content"])
        
        # === 추가 질문 입력창 ===
        if prompt := st.chat_input("AI 선생님에게 궁금한 점을 물어보세요 (예: 제가 생각한 답이 맞나요?)"):
            # 사용자 질문을 messages에 추가
            st.session_state.messages.append({
                "role": "user",
                "content": prompt
            })
            
            # AI 응답 생성
            with st.spinner("생각하는 중..."):
                response = chat_with_claude(
                    st.session_state.messages,
                    st.session_state.uploaded_image_data,
                    st.session_state.image_media_type
                )
                
                # 응답을 messages에 추가
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response
                })
            
            # 페이지 새로고침 (통합 메시지 출력 루프가 모든 메시지를 표시)
            st.rerun()
        
    except Exception as e:
        st.error(f"이미지를 불러오는 중 오류가 발생했습니다: {e}")

else:
    # 이미지가 없으면 세션 초기화
    if st.session_state.messages or st.session_state.image_analyzed:
        st.session_state.messages = []
        st.session_state.uploaded_image_data = None
        st.session_state.image_media_type = None
        st.session_state.image_analyzed = False

