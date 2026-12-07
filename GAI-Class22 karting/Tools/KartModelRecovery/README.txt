Karting 기존 AI 복구 (2026-12-01)

사용 방법
- Assets/Karting/Scenes/MLTraining/KartClassic_Training.unity 또는 KartClassic_TrainingDemo.unity를 열고 Play.
- 연결된 기존 AI 모델이 자동으로 주행한다. 키보드 운전은 MainScene에서 한다.
- Behavior Parameters: Default, Model: KartClassic_NeuralNetwork_Compatible, Discrete Branches: 3 / 3.
- 현재 배치된 KartAgent의 Mode=Inferencing은 기존 모델 시연 설정이다.
- 새 학습은 별도의 Python ML-Agents trainer와 수업용 학습 설정이 필요하다. 새 학습 실행 자체는 이번 복구에서 검증하지 않았다.
- Default에서 trainer가 실행 중이지 않으면 연결 안내 후 내장 모델로 추론한다. 이것은 모델 누락 경고와 다르다.

복구 내용
- 원본 KartClassic_NeuralNetwork.nn은 보존했다.
- Barracuda binary v16 원본 가중치/신경망을 ONNX로 변환했다. 재학습 모델이 아니다.
- ML-Agents 현재 인터페이스에 맞춰 obs_0, 이산 행동 출력 및 metadata를 추가했다.
- 원본의 두 3개 행동 분포를 보존하고 Multinomial로 행동을 선택한다.
- 256개 입력/마스크에 대해 원본 가중치를 사용하는 독립 NumPy 계산과 ONNX Runtime 결과를 비교했다. 최대 log probability 오차 3.815e-6.
- 중복 ONNX importer를 유발한 구형 Barracuda 패키지는 다시 설치하지 않았다.
- 모델을 MLAgent prefab에 연결하고 ActionSpec 3,3을 명시했다.
- KartAgent.Awake에서 부모 Agent.Awake를 호출하도록 수정했다.
- 네 TrainingTracks prefab의 체크포인트 66개를 TrainingCheckpoints(layer14)에 맞췄다. 기존 Track(layer11)은 CheckpointMask와 달라 통과 갱신이 되지 않았다.

변환 재현 (게임 실행에는 Python 설치 불필요)
프로젝트 루트에서 별도 Python 환경에 requirements.txt 설치 후:
  python -m pip install -r Tools/KartModelRecovery/requirements.txt
  python Tools/KartModelRecovery/convert_model.py
변환은 원본 .nn을 읽고 Compatible.onnx를 생성한다. conversion-validation.json에 해시와 수치 검증 결과를 저장한다.
파서는 Unity 공식 Barracuda 3.0.2 ModelLoader.cs의 binary v16 구조를 따른다:
https://packages.unity.com/com.unity.barracuda/-/com.unity.barracuda-3.0.2.tgz

Unity 실제 주행 검증
- KartClassic_Training에서 약 56초 동안 기존 모델로 자동 주행했다.
- 체크포인트 0→1→2→3→4→5→6→7→8→9→0 순서의 순환을 기록했다.
- 주행 속도는 대부분 약 14.9이며 직선/코너를 따라 이동했다.
- training-rollout.txt와 driving-validation.json에 실제 측정 기록을 보존했다.
- 검증용 Editor 스크립트는 제거했다.
