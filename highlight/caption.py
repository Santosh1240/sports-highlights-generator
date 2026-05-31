from utils.models import EventType


def build_caption(event_type: EventType, extra_text: str | None = None) -> str:
    base = {
        EventType.SIX: "A brilliant SIX by the batsman!",
        EventType.FOUR: "A classy FOUR races to the boundary!",
        EventType.WICKET: "WICKET! A massive breakthrough!",
    }[event_type]
    if extra_text:
        return f"{base} {extra_text}"
    return base
