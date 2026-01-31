import threading
import time
from playsound import playsound
import os
from .zte_modem_api import zte_modem

class WarningManager:
    def __init__(self, target_number, zte_ip, zte_pass):
        self.target_number = target_number
        self.zte_ip = zte_ip
        self.zte_pass = zte_pass
        self.modem = None
        
        # Flags
        self.flags = {
            "Phone": False,
            "Cigarette": False,
            "Texting": False,
            "Distraction": False
        }
        
        # Counters
        self.counters = {
            "Phone": 0, "Phone2": 0,
            "Cigarette": 0, "Cigarette2": 0,
            "Texting": 0, "Texting2": 0,
            "Distraction": 0
        }
        
        # Initialize Modem in a separate thread to avoid blocking startup if network is down
        threading.Thread(target=self._init_modem, daemon=True).start()

    def _init_modem(self):
        try:
            if self.zte_ip and self.zte_pass:
                self.modem = zte_modem(self.zte_ip, self.zte_pass)
        except Exception as e:
            print(f"Failed to initialize ZTE modem: {e}")

    def play_sound_conveyor(self, conveyor):
        # Global lock or flag could be used here if needed, but original code just toggled a flag
        # Assuming one sound playback at a time isn't strictly enforced by the original code's logic 
        # (it used a global SoundWarnFlag, let's replicate that if needed)
        for sound in conveyor:
            try:
                playsound(sound)
            except Exception as e:
                print(f"Error playing sound {sound}: {e}")

    def start_warn(self, conveyor):
        threading.Thread(target=self.play_sound_conveyor, args=([conveyor]), daemon=True).start()

    def get_sound_file(self, warn_type, person="Fatma"):
        return f"./wav/{warn_type} - {person}.wav"

    def send_sms(self, message):
        if self.modem:
            threading.Thread(target=self.modem.send_sms, args=(self.target_number, message), daemon=True).start()
        else:
            print(f"Simulating SMS to {self.target_number}: {message}")

    def _toggle_flag(self, flag_name, duration=30):
        time.sleep(duration)
        self.flags[flag_name] = False

    def handle_phone_warning(self, person):
        if self.flags["Phone"]:
            return

        self.flags["Phone"] = True
        self.counters["Phone"] += 1
        
        # Start the reset timer thread
        threading.Thread(target=self._toggle_flag, args=("Phone",), daemon=True).start()
        
        # Warning logic
        if self.counters["Phone"] > 3:
            self.counters["Phone"] = 0
            self.counters["Phone2"] += 1
            self.start_warn([self.get_sound_file("PhoneCallWarn", person)])
            
            if self.counters["Phone2"] > 1:
                self.counters["Phone2"] = 0
                self.send_sms("01**29* plakali aracin surucusu, arac kullanirken telefon gorusmesi yapmaktadir.")
        else:
            # Immediate warning for detection? Original code seemed to only warn on >3 count?
            # Looking at original: if PhoneCall and not PhoneWarnFlag: conveyor.append... start()
            # The original logic triggered an immediate sound, AND started the thread which counted up.
            pass
            
    # Re-reading original logic:
    # if PhoneCall and not PhoneWarnFlag:
    #    conveyor.append(Warn_Conveyor("PhoneCall", Person))
    #    PhoneWarnFlag = True
    #    phn_trd.start()
    #
    # phn_trd -> PhoneWarnFlagToggle
    #    PhoneWarnCounter += 1
    #    if PhoneWarnCounter > 3: ... Send SMS ...
    #    time.sleep(30)
    #    PhoneWarnFlag = False
    
    # So: Immediate sound "PhoneCall", then Thread(Counter++, sleep 30, Flag=False).
    
    def trigger_phone_warning(self, person):
        if not self.flags["Phone"]:
            # 1. Play immediate sound
            self.start_warn([self.get_sound_file("PhoneCall", person)])
            self.flags["Phone"] = True
            
            # 2. Start thread to update counters and reset flag
            threading.Thread(target=self._process_phone_logic, args=(person,), daemon=True).start()

    def _process_phone_logic(self, person):
        self.counters["Phone"] += 1
        if self.counters["Phone"] > 3:
            self.counters["Phone"] = 0
            self.counters["Phone2"] += 1
            self.start_warn([self.get_sound_file("PhoneCallWarn", person)])
            if self.counters["Phone2"] > 1:
                self.counters["Phone2"] = 0
                self.send_sms("01**29* plakali aracin surucusu, arac kullanirken telefon gorusmesi yapmaktadir.")
        time.sleep(30)
        self.flags["Phone"] = False

    def trigger_cigarette_warning(self, person):
        if not self.flags["Cigarette"]:
            self.start_warn([self.get_sound_file("Cigarette", person)])
            self.flags["Cigarette"] = True
            threading.Thread(target=self._process_cigarette_logic, args=(person,), daemon=True).start()

    def _process_cigarette_logic(self, person):
        self.counters["Cigarette"] += 1
        if self.counters["Cigarette"] > 3:
            self.counters["Cigarette"] = 0
            self.counters["Cigarette2"] += 1
            self.start_warn([self.get_sound_file("CigaretteWarn", person)])
            if self.counters["Cigarette2"] > 1:
                self.counters["Cigarette2"] = 0
                self.send_sms("01**29* plakali aracin surucusu, direksiyon basinda sigara kullanmaktadir.")
        time.sleep(30)
        self.flags["Cigarette"] = False

    def trigger_texting_warning(self, person):
        if not self.flags["Texting"]:
            self.start_warn([self.get_sound_file("Texting", person)])
            self.flags["Texting"] = True
            threading.Thread(target=self._process_texting_logic, args=(person,), daemon=True).start()

    def _process_texting_logic(self, person):
        self.counters["Texting"] += 1
        if self.counters["Texting"] > 3:
            self.counters["Texting"] = 0
            self.counters["Texting2"] += 1
            self.start_warn([self.get_sound_file("TextingWarn", person)])
            if self.counters["Texting2"] > 1:
                self.counters["Texting2"] = 0
                self.send_sms("01**29* plakali aracin surucusu, arac kullanirken cep telefonu ile mesajlasmaktadir.")
        time.sleep(30)
        self.flags["Texting"] = False

    def trigger_distraction_warning(self, person, level):
        if not self.flags["Distraction"]:
            # Original: if distractionLevel.item()*100 > 40.0 and not DistractionWarnFlag:
            self.start_warn([self.get_sound_file("DistractionLevel", person)])
            self.flags["Distraction"] = True
            threading.Thread(target=self._process_distraction_logic, args=(person,), daemon=True).start()

    def _process_distraction_logic(self, person):
        self.counters["Distraction"] += 1
        if self.counters["Distraction"] % 2 == 1:
            self.send_sms("01**29* plakali aracin surucusunun dikkat daginikligi seviyesi cok yuksek!")
        time.sleep(30)
        self.flags["Distraction"] = False
