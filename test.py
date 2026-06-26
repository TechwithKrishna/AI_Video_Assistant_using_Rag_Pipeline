from utils.audio_processor import process_input
from Core.transcribes import transcribe_all

source='https://www.youtube.com/watch?v=pN-LfxNFiTc'

chunks=process_input(source)

print(transcribe_all(chunks))