# Rosaeli

A high-quality Ukrainian Text-to-Speech (TTS) API service built with FastAPI and StyleTTS2. This service provides natural-sounding Ukrainian speech synthesis with support for multiple voices.

> **Note**: This project is based on and forked from [patriotyk/styletts2-ukrainian](https://huggingface.co/spaces/patriotyk/styletts2-ukrainian) HuggingFace Space. The original implementation has been adapted into a FastAPI service with improved structure and configuration management.

## Features

- 🎙️ **High-Quality Ukrainian TTS** - Powered by StyleTTS2 Ukrainian multispeaker model
- 🗣️ **31 Pre-configured Voices** - Wide selection of Ukrainian voices
- 🔤 **Advanced Text Processing** - Automatic IPA conversion and stress marking
- ⚡ **Fast API** - RESTful API built with FastAPI
- 🎛️ **Configurable** - Pydantic-based configuration system
- 📦 **Self-Contained** - All voices included in the package

## Installation

### Prerequisites

- Python 3.12+
- [uv](https://github.com/astral-sh/uv) (recommended) or pip

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd rosaeli
```

2. Install dependencies using uv:
```bash
uv sync
```

Or using pip:
```bash
pip install -e .
```

3. Activate the virtual environment:
```bash
source .venv/bin/activate  # On macOS/Linux
# or
.venv\Scripts\activate  # On Windows
```

## Quick Start

### Running the API Server

```bash
# Using uv
uv run uvicorn src.app:app --reload

# Or using make
make run

# Or directly
python -m uvicorn src.app:app --reload
```

The API will be available at `http://localhost:8000`

### API Documentation

Once the server is running, visit:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## Usage

### Python API

```python
from src.t2s.services import TTSService

# Initialize the service
tts_service = TTSService()

# List available voices
voices = tts_service.list_available_voices()
print(f"Available voices: {voices}")

# Synthesize speech
audio_data, sample_rate, duration = tts_service.synthesize(
    text="Привіт, це тест системи перетворення тексту в мову.",
    voice_name="Анастасія Павленко",
    speed=1.0
)

# Save to file
with open("output.wav", "wb") as f:
    f.write(audio_data)
```

### REST API

#### List Available Voices

```bash
curl http://localhost:8000/t2s/voices
```

Response:
```json
{
  "voices": ["Анастасія Павленко", "Артем Окороков", ...],
  "count": 31
}
```

#### Synthesize Speech

```bash
curl -X POST "http://localhost:8000/t2s/synthesize" \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Привіт, це тест системи перетворення тексту в мову.",
    "voice_name": "Анастасія Павленко",
    "speed": 1.0
  }'
```

Response:
```json
{
  "audio_data": "base64_encoded_wav_data",
  "sample_rate": 24000,
  "duration": 2.5
}
```

## Configuration

Configuration is managed through Pydantic settings. You can configure the service via:

### Environment Variables

```bash
# TTS Model Configuration
export TTS__HF_MODEL_ID="patriotyk/styletts2_ukrainian_multispeaker"
export TTS__SAMPLE_RATE=24000
export TTS__DEVICE="cuda"  # or "cpu"
export TTS__MIN_SPEED=0.7
export TTS__MAX_SPEED=1.3
export TTS__DEFAULT_SPEED=1.0

# Application Settings
export APP_NAME="rosaeli"
export DEBUG=false
export LOG_LEVEL="INFO"
```

### .env File

Create a `.env` file in the project root:

```env
TTS__HF_MODEL_ID=patriotyk/styletts2_ukrainian_multispeaker
TTS__SAMPLE_RATE=24000
TTS__DEVICE=cuda
TTS__MIN_SPEED=0.7
TTS__MAX_SPEED=1.3
TTS__DEFAULT_SPEED=1.0

APP_NAME=rosaeli
DEBUG=false
LOG_LEVEL=INFO
```

## Available Voices

The service includes 31 pre-configured Ukrainian voices:

- Анастасія Павленко
- Артем Окороков
- Вʼячеслав Дудко
- Вероніка Дорош
- Вікторія Левченко
- Влада Муравець
- Гаська Шиян
- Денис Денисенко
- Інна Гелевера
- Катерина Потапенко
- Кирило Татарченко
- Людмила Чиркова
- Марина Панас
- Марися Нікітюк
- Марічка Штирбулова
- Марта Мольфар
- Матвій Ніколаєв
- Михайло Тишин
- Олександр Ролдугін
- Олена Шверк
- Павло Буковський
- Петро Філяк
- Поліна Еккерт
- Поліна Еккерт(хлопчик)
- Роман Куліш
- Слава Красовська
- Тарас Василюк
- Тетяна Гончарова
- Тетяна Лукинюк
- Юрій Вихованець
- Юрій Кудрявець

## Text Processing

The service includes advanced text processing:

- **Automatic Stress Marking**: Uses `ukrainian-word-stress` for automatic stress detection
- **IPA Conversion**: Converts Ukrainian text to International Phonetic Alphabet using `ipa-uk`
- **Manual Stress Marking**: Use `+` after a stressed syllable (e.g., `Му+дрого`)
- **Text Splitting**: Automatically splits long texts into sentences for better quality
- **Unicode Normalization**: Handles various dash and quote characters

### Example with Manual Stress

```python
text = "Ярослав Му+дрого"  # + marks stress on "Му"
audio_data, sr, duration = tts_service.synthesize(
    text=text,
    voice_name="Олександр Ролдугін"
)
```

## Project Structure

```
rosaeli/
├── src/
│   ├── app.py                 # FastAPI application
│   ├── core/                  # Core module
│   │   ├── __init__.py
│   │   └── config.py          # Configuration management
│   └── t2s/                   # Text-to-Speech module
│       ├── __init__.py
│       ├── routes.py           # API routes
│       ├── schemas/            # Pydantic schemas
│       │   ├── request.py
│       │   └── response.py
│       ├── services/           # Business logic
│       │   └── tts_service.py # TTS service implementation
│       └── voices/             # Voice style files (.pt)
├── notebooks/                  # Jupyter notebooks for testing
├── design/                     # Design documentation
├── pyproject.toml              # Project configuration
├── Makefile                    # Common commands
└── README.md                   # This file
```

## Development

### Running Tests

```bash
# Using make
make test

# Or directly
pytest
```

### Code Quality

```bash
# Linting
make lint

# Formatting
make format
```

### Jupyter Notebooks

Test the TTS service interactively:

```bash
jupyter notebook notebooks/test_tts_service.ipynb
```

## API Endpoints

### `GET /`
Root endpoint - returns API information

### `GET /health`
Health check endpoint

### `GET /t2s/voices`
List all available voices

**Response:**
```json
{
  "voices": ["voice1", "voice2", ...],
  "count": 31
}
```

### `POST /t2s/synthesize`
Synthesize speech from text

**Request Body:**
```json
{
  "text": "Text to synthesize",
  "voice_name": "Анастасія Павленко",
  "speed": 1.0,
  "style_path": null
}
```

**Response:**
```json
{
  "audio_data": "base64_encoded_wav",
  "sample_rate": 24000,
  "duration": 2.5
}
```

## Dependencies

- **FastAPI** - Modern web framework
- **StyleTTS2** - Ukrainian TTS model
- **ipa-uk** - Ukrainian IPA conversion
- **ukrainian-word-stress** - Stress marking
- **PyTorch** - Deep learning framework
- **Pydantic** - Data validation and settings

See `pyproject.toml` for the complete list.

## License

[Add your license here]

## Acknowledgments

This project is based on the excellent work by [patriotyk](https://huggingface.co/patriotyk):

- **Original HuggingFace Space**: [patriotyk/styletts2-ukrainian](https://huggingface.co/spaces/patriotyk/styletts2-ukrainian) - The original Gradio-based implementation that this project is forked from
- **StyleTTS2 Ukrainian Model**: [patriotyk/styletts2_ukrainian_multispeaker](https://huggingface.co/patriotyk/styletts2_ukrainian_multispeaker) - The underlying TTS model
- **Supporting Libraries**:
  - [ipa-uk](https://github.com/patriotyk/ipa-uk) - Ukrainian IPA conversion
  - [ukrainian-word-stress](https://github.com/patriotyk/ukrainian-word-stress) - Ukrainian stress marking
  - [styletts2-inference](https://github.com/patriotyk/styletts2-inference) - StyleTTS2 inference library

We are grateful to the original authors for their work on Ukrainian TTS technology.

## Contributing

[Add contribution guidelines here]

## Support

[Add support information here]

