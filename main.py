import cv2
import numpy as np
import mediapipe as mp
import pygame
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

def generate_acoustic_piano_sound(frequency, duration=2.0, sample_rate=44100):
    """Synthesizes a realistic acoustic piano timber using harmonic resonance modeling."""
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    
    # 1. Acoustic Piano Overtones Modeling
    # Pianos have prominent lower harmonics and softer higher overtones
    fundamental = np.sin(2 * np.pi * frequency * t)
    h2 = 0.50 * np.sin(2 * np.pi * (2 * frequency) * t)
    h3 = 0.25 * np.sin(2 * np.pi * (3 * frequency) * t)
    h4 = 0.12 * np.sin(2 * np.pi * (4 * frequency) * t)
    h5 = 0.06 * np.sin(2 * np.pi * (5 * frequency) * t)
    
    raw_wave = fundamental + h2 + h3 + h4 + h5
    
    # 2. ADSR Envelope Math Simulation
    # Pianos spike instantly (attack), then decay slowly over time
    attack_time = 0.005  # 5ms lightning-fast hammer strike
    decay_rate = 2.5     # Determines how quickly string vibration fades
    
    envelope = np.ones_like(t)
    attack_samples = int(attack_time * sample_rate)
    
    # Sharp linear attack phase
    envelope[:attack_samples] = np.linspace(0, 1, attack_samples)
    # Exponential decay phase modeling authentic acoustic dampening
    envelope[attack_samples:] = np.exp(-decay_rate * (t[attack_samples:] - attack_time))
    
    # Combine wave dynamics and normalize to 16-bit audio range
    audio_signal = raw_wave * envelope
    audio_signal = (audio_signal / np.max(np.abs(audio_signal)) * 32767).astype(np.int16)
    
    # Convert mono stream into a C-contiguous stereo array layout
    stereo_audio = np.vstack((audio_signal, audio_signal)).T.copy(order='C')
    return pygame.sndarray.make_sound(stereo_audio)

def main():
    # Initialize high-polyphony stereo audio channels
    pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
    pygame.mixer.set_num_channels(32) # Increased to 32 to handle multi-finger chord arrays safely

    c4_scale = [261.63, 293.66, 329.63, 349.23, 392.00, 440.00, 493.88, 523.25]
    c5_scale = [523.25, 587.33, 659.25, 698.46, 783.99, 880.00, 987.77, 1046.50]
    
    print("Generating acoustic string textures... Please wait a moment.")
    sounds_low = [generate_acoustic_piano_sound(f) for f in c4_scale]
    sounds_high = [generate_acoustic_piano_sound(f) for f in c5_scale]
    key_names = ["C", "D", "E", "F", "G", "A", "B", "C5"]

    # Main active state arrays for individual keys
    key_states = [False] * 8
    active_channels = [None] * 8
    
    sustain_active = False
    octave_high_active = False
    sustain_latched = False
    octave_latched = False

    # Initialize Hand Landmarker to detect up to 2 hands for full polyphony capabilities
    base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
    options = vision.HandLandmarkerOptions(
        base_options=base_options, running_mode=vision.RunningMode.VIDEO,
        num_hands=2, min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5
    )
    detector = vision.HandLandmarker.create_from_options(options)
    
    cap = cv2.VideoCapture(0)
    frame_count = 0

    print("=== Multi-Finger Acoustic AR Piano Active! ===")

    while True:
        ret, frame = cap.read()
        if not ret: break

        frame = cv2.flip(frame, 1)
        height, width, _ = frame.shape
        frame_count += 1

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = int((frame_count / 30.0) * 1000)
        detection_result = detector.detect_for_video(mp_image, timestamp_ms)

        # Setup Spatial Layout Dimensions
        num_keys = 8
        key_width = width // num_keys
        piano_start_y = int(height * 0.55)
        piano_end_y = height - 15

        pad_w, pad_h = 160, 50
        sustain_box = ((20, 20), (20 + pad_w, 20 + pad_h))
        octave_box = ((width - 20 - pad_w, 20), (width - 20, 20 + pad_h))

        current_frame_keys = [False] * 8
        finger_on_sustain = False
        finger_on_octave = False

        # 3. Multi-Hand / Multi-Finger Mapping Engine
        if detection_result.hand_landmarks:
            for hand_landmarks in detection_result.hand_landmarks:
                # Track ALL FIVE fingertip IDs: 4=Thumb, 8=Index, 12=Middle, 16=Ring, 20=Pinky
                fingertip_ids = [4, 8, 12, 16, 20]
                
                for tip_id in fingertip_ids:
                    tip = hand_landmarks[tip_id]
                    cx = int(tip.x * width)
                    cy = int(tip.y * height)
                    
                    # Draw subtle green indicator targets for all working fingertips
                    cv2.circle(frame, (cx, cy), 8, (0, 255, 0), -1)

                    # Piano Key Matrix Mapping
                    if piano_start_y <= cy <= piano_end_y:
                        k_idx = cx // key_width
                        if 0 <= k_idx < num_keys:
                            current_frame_keys[k_idx] = True

                    # Check menu buttons against fingertips
                    if sustain_box[0][0] <= cx <= sustain_box[1][0] and sustain_box[0][1] <= cy <= sustain_box[1][1]:
                        finger_on_sustain = True
                    if octave_box[0][0] <= cx <= octave_box[1][0] and octave_box[0][1] <= cy <= octave_box[1][1]:
                        finger_on_octave = True

        # Process Feature Toggle States
        if finger_on_sustain:
            if not sustain_latched:
                sustain_active = not sustain_active
                sustain_latched = True
        else: sustain_latched = False

        if finger_on_octave:
            if not octave_latched:
                octave_high_active = not octave_high_active
                octave_latched = True
        else: octave_latched = False

        active_sound_pool = sounds_high if octave_high_active else sounds_low

        # Render Interface Layout
        overlay = np.zeros_like(frame)
        sustain_color = (0, 255, 0) if sustain_active else (100, 100, 100)
        octave_color = (0, 165, 255) if octave_high_active else (100, 100, 100)
        
        cv2.rectangle(overlay, sustain_box[0], sustain_box[1], sustain_color, -1)
        cv2.putText(overlay, f"SUSTAIN: {'ON' if sustain_active else 'OFF'}", (sustain_box[0][0] + 15, sustain_box[0][1] + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        cv2.rectangle(overlay, octave_box[0], octave_box[1], octave_color, -1)
        cv2.putText(overlay, f"OCTAVE: {'HIGH' if octave_high_active else 'REG'}", (octave_box[0][0] + 15, octave_box[0][1] + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        for i in range(num_keys):
            x1 = i * key_width
            x2 = (i + 1) * key_width
            
            # Sound Trigger Event
            if current_frame_keys[i] and not key_states[i]:
                if active_channels[i] and active_channels[i].get_busy():
                    active_channels[i].stop()
                active_channels[i] = active_sound_pool[i].play()
                key_states[i] = True
                
            # Key Release Event
            elif not current_frame_keys[i] and key_states[i]:
                key_states[i] = False
                if not sustain_active and active_channels[i]:
                    active_channels[i].stop()

            # Color key block dynamically based on state
            if key_states[i]:
                draw_color = (255, 192, 0) # Smooth amber/orange tone for clean visual feedback
            else:
                draw_color = (245, 245, 245) if i % 2 == 0 else (255, 255, 255)

            cv2.rectangle(overlay, (x1, piano_start_y), (x2, piano_end_y), draw_color, -1)
            note_label = f"{key_names[i]}{'5' if octave_high_active and i < 7 else ('6' if octave_high_active and i==7 else '4') if i < 7 else '5'}"
            cv2.putText(overlay, note_label, (x1 + (key_width // 2) - 12, piano_start_y + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (50, 50, 50), 2)
            cv2.rectangle(overlay, (x1, piano_start_y), (x2, piano_end_y), (0, 0, 0), 1)

        # Compound transparent frame elements together
        cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)

        cv2.imshow("AR Acoustic Multi-Piano - Full Build", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    detector.close()
    pygame.mixer.quit()

if __name__ == "__main__":
    main()