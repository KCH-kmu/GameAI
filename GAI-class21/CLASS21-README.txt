Game Artificial Intelligence - Class 21 / WallJump
=================================================

1. 실행
- Open-Class21.cmd를 실행하거나 Unity Hub에서 이 폴더를 Add합니다.
- Unity 버전: 6000.6.0f1 (기존 GAI-class20과 동일).
- Assets/Scenes/Class21WallJumpDemo.unity를 열고 Play를 누릅니다.
- 벽 없음 / 낮은 벽 / 높은 벽의 세 환경을 동시에 볼 수 있습니다.
- 화면의 Overview, No wall, Small wall, Big wall 버튼으로 카메라를 바꿉니다.
- 예제 모델은 기존 ml-agents-4.1.0에서 가져온 사전 학습 모델입니다.
  이번 작업에서 새로 학습한 모델이라고 표시하지 않습니다.

2. 재사용한 기존 프로젝트
- GAI-class20: Packages, ProjectSettings, 그래픽 설정 에셋 및 입력 설정.
- ml-agents-4.1.0/Project: WallJump 프리팹, 메시, 머티리얼, 모델 및 관련 코드.
- 기존 프로젝트 원본 파일은 수정하지 않습니다.
- 예제의 Standard 머티리얼을 표시하도록 새 프로젝트는 Built-in 렌더링을 사용합니다.
- ML-Agents 패키지와 Python 가상환경은 옆 폴더의 기존 설치를 재사용합니다.
  이 프로젝트만 다른 PC로 옮기면 해당 의존성을 함께 준비해야 합니다.
- 원본 라이선스: ML-Agents-LICENSE.md.

3. 준비된 씬
- Class21WallJumpDemo.unity: 사전 학습 모델, 3가지 상황 고정, Inference Only.
- Class21WallJumpTraining.unity: 24개 환경, 상황 무작위, 모델 연결 해제, Default.
- Class21WallJumpManual.unity: 한 환경을 직접 조작, Heuristic Only.
  W/S 전후 이동, A/D 회전, Q/E 좌우 이동, Space 점프.
  Practice 버튼으로 벽 높이를 선택할 수 있습니다.
- Class21 메뉴에서 각 씬을 열거나 다시 만들 수 있습니다.
  Create or rebuild scenes는 이 세 개의 생성 씬을 다시 작성합니다.

4. 교재의 핵심 구현
- 벽 없음과 낮은 벽: SmallWallJump.
- 높은 벽: BigWallJump, 흰 블록을 발판으로 사용.
- 학습 중 설정 번호 0~4 무작위 선택: 0 벽 없음, 1 낮은 벽, 2~4 높은 벽.
- 매 에피소드 시작 후 SetModel로 해당 행동 이름과 신경망을 선택.
- Ray Perception Sensor 3D 2개, 각각 7개의 레이.
- 벡터 관찰: 바닥 중심 기준 상대 위치 / 20, 접지 여부.
  재사용한 예제 코드의 상대 좌표를 유지해 여러 환경과 사전 모델에 대응합니다.
- 이산 행동 분기: [3, 3, 3, 2].
- 매 행동 적용 -0.005, 도착 +1, 추락 -0.01을 AddReward로 누적.
  DecisionPeriod=5이며 행동은 중간 물리 스텝에도 반복 적용됩니다.
- 기존 예제의 -0.0005 스텝 비용 / -1 추락 보상을 교재 값에 맞췄습니다.
- 교재의 .nn 대신 현재 설치된 패키지에서 사용하는 .onnx 모델을 사용합니다.
- 사전 모델은 원본 보상으로 학습된 모델이므로 변경한 보상에 재학습된 것은 아닙니다.
- 교재의 목표 평균 보상 0.8은 참고값이며 성공률 80%를 뜻하지 않습니다.

5. 새로 학습하기
1) Unity에서 Class21/Open training scene을 선택합니다.
2) 이 폴더에서 PowerShell을 열고 실행합니다.
   .\Train-Class21.ps1
3) Listening on port 5004 메시지가 나오면 Unity Play를 누릅니다.
4) 두 정책 각각 300000스텝을 학습합니다. 실행 시간은 PC에 따라 다릅니다.
5) 결과는 results/<실행이름>/SmallWallJump.onnx 및 BigWallJump.onnx에 생성됩니다.
6) Unity Play를 끄고 Class21/Apply newly trained ONNX models를 선택합니다.
7) 두 모델이 들어 있는 실행 결과 폴더를 선택합니다.
8) 별도 Class21WallJumpTrained.unity 씬이 만들어집니다.

명시한 실행 이름으로 재개:
  .\Train-Class21.ps1 -RunId WallJump_Class21_예시 -Resume
새 실행에 기존 결과를 강제로 덮어쓰는 옵션은 사용하지 않습니다.

6. 검증 기록
- Diagnostics/scene-validation.txt: 씬별 에이전트 수, 참조, 센서, 행동 분기 검사.
- Diagnostics/playmode-smoke.json: 예제 모델을 실제 Play 모드에서 실행한 결과.
- 최신 실행 검증: 벽 없음 26/26, 낮은 벽 15/15, 높은 벽 8/8 목표 도착.
- Diagnostics/training-validation.json: 두 정책의 학습기 연결, PPO 업데이트,
  ONNX 저장 성공. 512스텝 목표의 짧은 검증으로 실제 기록은 정책별 704/565스텝입니다.
  Diagnostics/TrainingSmoke의 모델은 연결 검증용이며 기본 실행 모델로 사용하지 않습니다.
- Logs/setup-smoke.log: Unity 임포트, 컴파일 및 실행 로그.
- Logs/final-setup.log: 최종 씬 저장과 검증 완료, Unity 종료 코드 0.
- Logs/training-smoke.log 및 training-editor.log: 짧은 학습 검증 기록.
- Unity 6000.6의 SearchDatabase 검색 인덱서 내부 예외가 배치 실행 로그에 남았습니다.
  WallJump 스크립트 컴파일, 세 씬 검증, 모델 추론과 학습 연결은 모두 통과했습니다.
- 스모크 검증은 기본 작동 확인이며 장시간 학습 성능이나 평균 보상 0.8 달성을 보장하지 않습니다.

7. 코드 위치
- Assets/ML-Agents/Examples/WallJump/Scripts/WallJumpAgent.cs: 관찰, 행동, 보상, 모델 전환.
- Assets/Editor/Class21Setup.cs: 씬 생성, 검증, 학습된 모델 연결.
- Assets/Scripts/Class21Hud.cs: 실행 화면 및 검증 통계.
- config/WallJump.yaml: 두 정책의 PPO 학습 설정.
