# Sprawozdanie techniczne — Attention Tracker (Python Camera App)

## 1. Cel i koncepcja projektu

Celem projektu jest zbudowanie aplikacji desktopowej, która w czasie rzeczywistym
analizuje obraz z kamery internetowej i ocenia, czy użytkownik patrzy na ekran.
Gdy aplikacja wykryje, że uwaga użytkownika została oderwana od ekranu na czas
przekraczający zadany próg, podejmuje trzy reakcje:

1. wyświetla wizualną informację o stanie uwagi (`PATRZY NA EKRAN` / `ODWRÓCONY`),
2. uruchamia ciągły sygnał dźwiękowy (alarm),
3. otwiera w przeglądarce skonfigurowany adres URL (w projekcie demonstracyjnie
   oferty pracy), ograniczając tę akcję mechanizmem *cooldown*, aby nie otwierać
   strony wielokrotnie.

Po ponownym skupieniu wzroku na ekranie dźwięk jest natychmiast wyłączany.

Założeniem projektowym była praca w pełni lokalna — bez połączenia z serwerem
i bez wysyłania obrazu poza komputer użytkownika. Cała detekcja odbywa się na CPU.

## 2. Stos technologiczny i użyte biblioteki

| Biblioteka | Wersja (testowa) | Rola w projekcie |
|------------|------------------|------------------|
| **MediaPipe** | 0.10.33 | Detekcja twarzy i 478 punktów charakterystycznych (landmarków), w tym tęczówek oczu, przez model `face_landmarker.task`. |
| **OpenCV** (`opencv-python`) | 4.13.0 | Przechwytywanie obrazu z kamery (`VideoCapture`), konwersja przestrzeni barw BGR↔RGB. |
| **NumPy** | 2.4.4 | Reprezentacja klatek obrazu jako tablic `ndarray` i operacje numeryczne. |
| **Pillow** (`PIL`) | 12.2.0 | Konwersja klatki OpenCV do obiektu obrazu Tkinter (`ImageTk.PhotoImage`). |
| **Tkinter** | stdlib | Graficzny interfejs użytkownika (podgląd kamery, status, przyciski). |
| **pytest** | ≥7.0 | Testy jednostkowe. |

Dodatkowo aplikacja korzysta z modułów standardowych Pythona: `webbrowser`
(otwieranie URL), `subprocess` i `shutil` (sterowanie zewnętrznym odtwarzaczem
audio), `logging`, `time`, `enum`.

> **Uwaga instalacyjna:** `tkinter` jest częścią biblioteki standardowej, ale w
> wielu dystrybucjach Linuksa wymaga osobnego pakietu systemowego
> (`python3-tk`). Odtwarzanie dźwięku korzysta z zewnętrznego odtwarzacza
> dostępnego w systemie (`ffplay`, `mpg123`, `mpv` lub `cvlc`).

### Dlaczego MediaPipe Face Landmarker?

MediaPipe Face Landmarker zwraca gęstą siatkę **478 punktów** twarzy. Kluczowe
jest to, że ostatnie punkty (indeksy 468–477) opisują **tęczówki** obu oczu.
Dzięki temu nie trzeba samodzielnie trenować ani uruchamiać osobnego detektora
źrenic — położenie tęczówki względem kącików oka jest dostępne bezpośrednio,
co pozwala oszacować kierunek spojrzenia prostą operacją geometryczną.

## 3. Architektura rozwiązania

Aplikacja jest podzielona na luźno powiązane moduły o pojedynczej
odpowiedzialności. Spaja je `main.py` (pętla główna). Schemat przepływu danych:

```
                    +-------------------+
   kamera  ───────► |  cv2.VideoCapture |  (BGR ndarray)
                    +---------+---------+
                              │ frame
                              ▼
                    +-------------------+
                    |   GazeDetector    |  MediaPipe → landmarki
                    |   .analyze()      |  → is_looking (bool)
                    +---------+---------+  + klatka z naniesioną siatką
                              │ is_looking
                              ▼
                    +-------------------+
                    | AttentionMonitor  |  maszyna stanów + progi czasu
                    |   .update()       |  → FOCUSED / DISTRACTED
                    +---------+---------+
                              │ state
                  ┌───────────┼────────────┐
                  ▼                        ▼
        +-----------------+      +-------------------+
        | BrowserTrigger  |      |     Display       |
        | dźwięk + URL    |      | podgląd + status  |
        +-----------------+      +-------------------+
```

### 3.1 `config.py` — konfiguracja

Wszystkie parametry zebrane w jednym miejscu, co ułatwia strojenie czułości bez
zmian w logice:

```python
TARGET_URL: str = "https://praca.mcdonalds.pl/oferty-pracy/"
ALERT_SOUND_PATH: str = _os.path.join(_os.path.dirname(__file__), "beeping.mp3")
COOLDOWN_SECONDS: int = 5            # odstęp między otwarciami URL
DISTRACTION_THRESHOLD_SECONDS: float = 0.3   # czas braku focusu → DISTRACTED
CAMERA_INDEX: int = 0
GAZE_RATIO_MIN: float = 0.35         # dolny próg pozycji tęczówki
GAZE_RATIO_MAX: float = 0.65         # górny próg pozycji tęczówki
WINDOW_TITLE: str = "Attention Tracker"
FACE_LANDMARKER_MODEL: str = _os.path.join(
    _os.path.dirname(__file__), "face_landmarker.task"
)
```

### 3.2 `gaze_detector.py` — detekcja spojrzenia

Moduł ładuje model i dla każdej klatki zwraca parę `(is_looking, annotated)`.

**Zasada działania — wskaźnik położenia tęczówki.** Dla każdego oka bierzemy trzy
punkty w osi poziomej: zewnętrzny kącik oka, wewnętrzny kącik oka oraz środek
tęczówki. Liczymy, w której części szerokości oka znajduje się tęczówka:

$$
\text{ratio} = \frac{x_{\text{iris}} - \min(x_{\text{outer}}, x_{\text{inner}})}{\,|x_{\text{outer}} - x_{\text{inner}}|\,}
$$

Wartość `0.5` oznacza tęczówkę dokładnie pośrodku (wzrok na wprost). Odchylenie w
stronę `0` lub `1` oznacza spojrzenie w bok. Użytkownik jest uznany za patrzącego
na ekran, gdy dla **obu** oczu `ratio` mieści się w przedziale
`[GAZE_RATIO_MIN, GAZE_RATIO_MAX]`, czyli `[0.35, 0.65]`:

```python
def _is_looking_at_screen(self, landmarks, frame_width: int) -> bool:
    left_ratio = self._eye_ratio(
        landmarks, _LEFT_EYE_OUTER, _LEFT_EYE_INNER, _LEFT_IRIS, frame_width
    )
    right_ratio = self._eye_ratio(
        landmarks, _RIGHT_EYE_OUTER, _RIGHT_EYE_INNER, _RIGHT_IRIS, frame_width
    )
    if left_ratio is None or right_ratio is None:
        return False
    return (
        config.GAZE_RATIO_MIN <= left_ratio <= config.GAZE_RATIO_MAX
        and config.GAZE_RATIO_MIN <= right_ratio <= config.GAZE_RATIO_MAX
    )

@staticmethod
def _eye_ratio(landmarks, outer_idx, inner_idx, iris_idx, frame_width):
    if iris_idx >= len(landmarks):     # brak landmarków tęczówki → graceful fallback
        return None
    outer_x = landmarks[outer_idx].x * frame_width
    inner_x = landmarks[inner_idx].x * frame_width
    iris_x  = landmarks[iris_idx].x  * frame_width
    eye_width = abs(outer_x - inner_x)
    if eye_width < 1e-6:               # zabezpieczenie przed dzieleniem przez ~0
        return None
    left_x = min(outer_x, inner_x)
    return (iris_x - left_x) / eye_width
```

Współrzędne landmarków MediaPipe są znormalizowane do zakresu `[0, 1]`, dlatego
mnożymy je przez szerokość klatki, aby uzyskać piksele. Brak wykrytej twarzy
(np. użytkownik odszedł od kamery) skutkuje `is_looking = False`, co również
prowadzi do stanu rozproszenia.

Indeksy landmarków (zgodne z numeracją FaceMesh):

```python
_LEFT_EYE_OUTER  = 33;   _LEFT_EYE_INNER  = 133;  _LEFT_IRIS  = 468
_RIGHT_EYE_OUTER = 362;  _RIGHT_EYE_INNER = 263;  _RIGHT_IRIS = 473
```

Detektor dodatkowo nanosi na klatkę siatkę landmarków (`draw_landmarks`),
co daje czytelny podgląd działania modelu w oknie aplikacji.

### 3.3 `attention_monitor.py` — maszyna stanów uwagi

Moduł zamienia surowy strumień wartości `is_looking` na stabilny stan uwagi i
zapewnia dwa mechanizmy odporności:

- **Próg czasu rozproszenia** (`distraction_threshold`) — pojedyncze, chwilowe
  odwrócenie wzroku (np. mrugnięcie, krótki ruch głowy) nie przełącza stanu.
  Dopiero brak focusu utrzymujący się dłużej niż próg (0.3 s) daje `DISTRACTED`.
- **Cooldown** — niezależny licznik, który ogranicza częstotliwość akcji
  jednorazowych (otwieranie URL). Co istotne, **stan uwagi jest niezależny od
  cooldownu** — alarm dźwiękowy może działać, nawet gdy URL jest w cooldownie.

```python
class AttentionState(Enum):
    FOCUSED = auto()
    DISTRACTED = auto()


class AttentionMonitor:
    def update(self, is_looking: bool) -> AttentionState:
        if is_looking:
            self._distraction_start = None
            return AttentionState.FOCUSED

        now = time.monotonic()
        if self._distraction_start is None:
            self._distraction_start = now           # początek rozproszenia

        elapsed = now - self._distraction_start
        if elapsed >= self._distraction_threshold:
            return AttentionState.DISTRACTED
        return AttentionState.FOCUSED               # jeszcze w granicy tolerancji
```

Użycie `time.monotonic()` (zamiast `time.time()`) gwarantuje, że pomiar czasu nie
zostanie zaburzony zmianą zegara systemowego.

### 3.4 `browser_trigger.py` — akcje zewnętrzne

Odpowiada za dwie reakcje na rozproszenie: otwarcie URL i odtwarzanie dźwięku.
Otwieranie linku korzysta z modułu `webbrowser`. Dźwięk odtwarzany jest **w pętli**
przez pierwszy dostępny w systemie odtwarzacz — kod próbuje kolejno `ffplay`,
`mpg123`, `mpv`, `cvlc`, dzięki czemu jest przenośny między konfiguracjami:

```python
def start_sound(self) -> None:
    if self._sound_process is not None and self._sound_process.poll() is None:
        return                                   # dźwięk już gra — idempotencja
    if not os.path.exists(config.ALERT_SOUND_PATH):
        logger.warning("Brak pliku dźwięku: %s", config.ALERT_SOUND_PATH)
        return

    player_commands = (
        ("ffplay", ["ffplay", "-nodisp", "-autoexit", "-loop", "0", "-loglevel", "quiet", config.ALERT_SOUND_PATH]),
        ("mpg123", ["mpg123", "--loop", "-1", "-q", config.ALERT_SOUND_PATH]),
        ("mpv",    ["mpv", "--no-video", "--really-quiet", "--loop-file=inf", config.ALERT_SOUND_PATH]),
        ("cvlc",   ["cvlc", "--intf", "dummy", "--quiet", "--loop", config.ALERT_SOUND_PATH]),
    )
    for player, command in player_commands:
        if shutil.which(player):                 # pierwszy dostępny w PATH
            self._sound_process = subprocess.Popen(
                command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            return
    logger.warning("Brak wspieranego odtwarzacza audio (ffplay/mpg123/mpv/cvlc).")
```

Zatrzymanie dźwięku najpierw próbuje łagodnie zakończyć proces (`terminate`),
a po przekroczeniu krótkiego limitu czasu wymusza `kill`:

```python
def stop_sound(self) -> None:
    if self._sound_process is None:
        return
    if self._sound_process.poll() is not None:   # proces już zakończony
        self._sound_process = None
        return
    self._sound_process.terminate()
    try:
        self._sound_process.wait(timeout=0.5)
    except subprocess.TimeoutExpired:
        self._sound_process.kill()
        self._sound_process.wait(timeout=0.5)
    finally:
        self._sound_process = None
```

### 3.5 `display.py` — interfejs użytkownika (Tkinter)

GUI w stylu „ciemnej karty” pokazuje podgląd kamery (z naniesioną siatką
landmarków), kolorowy wskaźnik stanu, licznik cooldownu oraz przyciski
**START/STOP**. Klatka OpenCV (BGR) jest konwertowana do RGB, przeskalowywana i
opakowywana w `ImageTk.PhotoImage`:

```python
def render(self, frame, state, monitor):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb).resize((640, 480), Image.NEAREST)
    photo = ImageTk.PhotoImage(img)
    self._canvas.configure(image=photo)
    self._canvas.image = photo                   # utrzymanie referencji (GC)

    if state == AttentionState.FOCUSED:
        color, text = _COLOR_FOCUSED, "PATRZY NA EKRAN"
    else:
        color, text = _COLOR_DISTRACTED, "ODWROCONY"
    self._status_dot.itemconfig(self._dot_oval, fill=color)
    self._status_label.config(text=text, fg=color)
```

Przypisanie `self._canvas.image = photo` jest konieczne — bez utrzymania
referencji garbage collector usunąłby obraz i Tkinter wyświetliłby pustą etykietę.

### 3.6 `main.py` — pętla główna i przejścia stanów

`main.py` otwiera kamerę, tworzy wszystkie komponenty, podpina callbacki
przycisków i wykonuje pętlę renderowania. Sercem logiki jest reakcja na
**przejście** między stanami (a nie na sam stan), co zapobiega wielokrotnemu
wyzwalaniu akcji:

```python
if state == AttentionState.DISTRACTED and prev_state[0] != AttentionState.DISTRACTED:
    trigger.start_sound()                        # alarm zawsze przy wejściu w DISTRACTED
    if not monitor.is_in_cooldown():
        logger.info("Uwaga oderwana — otwieram %s", config.TARGET_URL)
        trigger.open_link()                      # URL tylko poza cooldownem
        monitor.start_cooldown()
elif state == AttentionState.FOCUSED and prev_state[0] == AttentionState.DISTRACTED:
    trigger.stop_sound()                         # natychmiastowe wyłączenie alarmu

prev_state[0] = state
```

Zwolnienie zasobów (zatrzymanie dźwięku, `cap.release()`) odbywa się w bloku
`finally`, dzięki czemu zamknięcie okna nigdy nie zostawia grającego procesu audio.

## 4. Główne problemy projektowe i ich rozwiązania

### Problem 1 — fałszywe przełączenia przez chwilowe odwrócenie wzroku
Mrugnięcie lub krótki ruch głowy generuje pojedyncze klatki `is_looking = False`.
**Rozwiązanie:** próg czasu rozproszenia (`DISTRACTION_THRESHOLD_SECONDS = 0.3 s`)
mierzony monotonicznym zegarem — stan zmienia się dopiero przy trwałym braku focusu.

### Problem 2 — wielokrotne otwieranie URL podczas długiego rozproszenia
**Rozwiązanie:** akcja wiązana z **przejściem** `FOCUSED → DISTRACTED`, dodatkowo
ograniczona cooldownem (`COOLDOWN_SECONDS = 5 s`). Stan uwagi pozostaje niezależny
od cooldownu, więc alarm działa również w czasie blokady URL.

### Problem 3 — dźwięk grający „za długo” lub niezatrzymany
**Rozwiązanie:** dźwięk startuje wyłącznie na wejściu w `DISTRACTED`, a `stop_sound()`
jest wywoływane przy powrocie do `FOCUSED`, przy STOP oraz w bloku `finally` przy
zamykaniu aplikacji. `start_sound()` jest idempotentne (nie uruchamia drugiego
procesu, jeśli pierwszy nadal gra).

### Problem 4 — przenośność odtwarzania audio
**Rozwiązanie:** wykrywanie dostępnego odtwarzacza przez `shutil.which` i fallback
między czterema programami zamiast twardego założenia o obecności jednego z nich.

### Problem 5 — brak landmarków tęczówki / brak twarzy
**Rozwiązanie:** `_eye_ratio` zwraca `None`, gdy brakuje punktów tęczówki lub
szerokość oka jest bliska zeru; brak twarzy daje `is_looking = False` — w obu
przypadkach logika degraduje się bezpiecznie do stanu rozproszenia.

## 5. Testy

Projekt ma 29 testów jednostkowych (`pytest`), pokrywających:

- **`AttentionMonitor`** — przejścia stanów, próg czasu, mechanikę cooldownu
  i jego niezależność od stanu uwagi;
- **`BrowserTrigger`** — wybór pierwszego dostępnego odtwarzacza, poprawny URL,
  idempotencję startu dźwięku, terminację procesu, ostrzeżenie przy braku playera;
- **`GazeDetector`** — kształt i typy zwracane przez `analyze`, zachowanie dla
  klatki bez twarzy;
- **`main`** — wyjście przy niedostępnej kamerze, wyzwolenie akcji w stanie
  `DISTRACTED`, brak akcji w `FOCUSED`, wyłączenie dźwięku po odzyskaniu focusu
  (komponenty mockowane);
- **`Display`** — brak mutacji klatki wejściowej, obsługa obu stanów (pipeline
  obrazu Tkinter stubowany, aby testy działały bez serwera graficznego);
- **`config`** — wartości domyślne i poprawność zakresu progów.

Uruchomienie:

```bash
./venv/bin/python -m pytest -q
# 29 passed
```

## 6. Uruchomienie aplikacji

```bash
# instalacja zależności
python -m venv venv
./venv/bin/pip install -r requirements.txt
# (Linux) odtwarzacz audio + tkinter, np.:
#   sudo pacman -S ffmpeg tk    /    sudo apt install ffmpeg python3-tk

# start
./run.sh
```

`run.sh` aktywuje virtualenv i uruchamia `main.py`. W oknie aplikacji należy
kliknąć **START TRACKING**, aby rozpocząć analizę.

## 7. Podsumowanie

Aplikacja realizuje pełny potok przetwarzania w czasie rzeczywistym:
**kamera → detekcja landmarków (MediaPipe) → oszacowanie spojrzenia → maszyna
stanów uwagi → reakcje (GUI + dźwięk + URL)**. Architektura modularna z
pojedynczą odpowiedzialnością modułów i zestaw testów jednostkowych zapewniają
czytelność oraz łatwość strojenia czułości. Kluczowe decyzje projektowe —
progowanie czasu rozproszenia, wiązanie akcji z przejściami stanów, cooldown
oraz idempotentne sterowanie dźwiękiem — eliminują typowe artefakty (migotanie
stanu, zwielokrotnione akcje, „zawieszony” alarm) i dają ergonomiczne działanie.
