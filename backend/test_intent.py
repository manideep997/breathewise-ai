import sys; sys.path.insert(0,'.')
from app.agent import _fallback, _detect_intent

air = {
    'pm2_5': 32.5, 'pm10': 36.0, 'nitrogen_dioxide': 3.8, 'ozone': 154.0,
    'pm25_us_aqi_estimate': 95, 'pm25_category': 'Moderate', 'pm25_emoji': 'Y',
    'pm10_us_aqi_estimate': 33, 'pm10_category': 'Good',     'pm10_emoji': 'G',
    'no2_category': 'Low',  'no2_emoji': 'G',
    'o3_category': 'High',  'o3_emoji': 'O',
    'overall_aqi_estimate': 95, 'overall_category': 'Moderate', 'overall_emoji': 'Y',
    'overall_health_note': 'Acceptable; unusually sensitive may be affected.',
    'timestamp': '2026-11-23T17:30', 'latitude': 9.07, 'longitude': 76.52,
    'place': {
        'readable_name': 'Clappana, Karunagappally, Kollam, India',
        'display_name': 'Clappana, Karunagappally, Kollam, Kerala 690525, India',
        'suburb': 'Clappana', 'city': 'Karunagappally',
        'district': 'Kollam', 'state': 'Kerala', 'country': 'India',
    },
}

tests = [
    'can I go jogging today?',
    'what is my exact location?',
    'how to improve indoor air quality?',
    'what does PM2.5 mean for my health?',
    'is the air quality good?',
    'can I open my windows at home?',
    'what are the best indoor plants?',
]

for q in tests:
    intent = _detect_intent(q)
    ans = _fallback(q, air)
    first = ans[:200].replace('\n', ' ')
    print(f"Q: {q}")
    print(f"   Intent: {intent}")
    print(f"   Answer: {first}")
    print()
