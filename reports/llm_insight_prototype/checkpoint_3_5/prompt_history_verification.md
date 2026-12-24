# 프롬프트 개발 이력 검증

- 판정: `clean_train_only`
- 최종 버전/hash: `qwen25_7b_train_fewshot_v2` / `0d1de1022f9b2044d8370b20c8a17b2ffe5e1bbd3216897634fa19f9055e3057`
- few-shot review_id: ['34851', '34859']
- zero-shot 최초 요청: `2026-09-29T07:14:10.147841+00:00`
- few-shot 요청 구간: `2026-09-29T07:16:09.992279+00:00` ~ `2026-09-29T07:16:39.755327+00:00`
- prompt 파일 수정 시각: `2026-09-29T07:16:39.772041+00:00`
- prompt metadata 동결 시각: `2026-09-29T07:17:59.399632+00:00`
- Dev 최초 요청: `2026-09-29T07:19:06.338107+00:00`
- Dev 최종 요청: `2026-09-29T07:22:15.003106+00:00`

## 근거

- 두 few-shot ID는 Train split에만 있고 Dev split에는 없다.
- frozen prompt의 두 입력 원문과 출력 속성·감성은 해당 Train 레코드 및 Train gold와 정확히 일치한다.
- frozen prompt에는 Dev review_id 및 선택된 Dev 원문 전체 문자열이 없다.
- 예시 생성 코드는 `load_gold_frame(config, "train")`만 호출한다.
- prompt v2 metadata 동결 시각은 Dev 최초 요청보다 이르다.
- 저장된 모든 7B Dev request의 system prompt hash가 최종 hash와 같다.
- 현재 private prompt hash 및 14B 사전검사 hash도 같은 값이다.
- 파일 시각만으로 인과를 단정하지 않고 request journal, split 소속, prompt 내용, 실행 코드를 함께 확인했다.

동일한 7B 개발 프롬프트를 적용한 통제 비교이며, 14B 전용 프롬프트 최적화 성능은 측정하지 않았다.
