from faster_whisper import WhisperModel

model_id = 'large-v3'
model2 = WhisperModel(
    model_id,
    device="auto",
    compute_type="int8",
    # download_root="models",
)
import numpy as np

AUDIO_PATH_1 = "/Users/atufapersonla/Downloads/projects/ai_genesis/test_audios/chunks/chunk_000.wav"
AUDIO_PATH_2 = "/Users/atufapersonla/Downloads/projects/voices/shahmeer_1.wav"
AUDIO_PATH_3 = "/Users/atufapersonla/Downloads/projects/voices/voices_chunk_overlaps/atufa_1_chunk_0_x.npy"
audio = np.load(AUDIO_PATH_3)
# segments, info = model2.transcribe(AUDIO_PATH_2, multilingual=True, chunk_length=2)
# final_
# for k in segments:
#     print(k.start, k.end, k.text)

  # Transcription with built-in chunking + automatic language detection
segments_transcribe_3_1, info_3_1 = model2.transcribe(
      audio=audio,
      language='ur',                 # allow auto detection
      task="transcribe",
      chunk_length=10,                # smaller → better per-segment detection
      beam_size=5,
      best_of=1,
      temperature=0.1,
      condition_on_previous_text=False,
      # vad_filter=True,
      # vad_parameters={"min_silence_duration_ms": 200},
      without_timestamps=False,
      # initial_prompt='hindi and English',
    #   multilingual=True,
      # clip_timestamps=
  )

# first_segment = next(segments_transcribe_3_1, None)

final_transcript_3_1 = ''
for seg in segments_transcribe_3_1:
    print(f"[{seg.start:.2f} → {seg.end:.2f}]  {seg.text}")
    final_transcript_3_1 += seg.text
# print(first_segment)
print("------ FINAL TRANSCRIPT ------")
print(final_transcript_3_1)