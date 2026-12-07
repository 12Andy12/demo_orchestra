def pick_backends(urls: list[str], thread_id: str) -> list[str]:
    """Один и тот же тред начинает с одной и той же ноды. Остальные — запас."""
    if not urls:
        return []
    start = sum(thread_id.encode()) % len(urls)
    return urls[start:] + urls[:start]
