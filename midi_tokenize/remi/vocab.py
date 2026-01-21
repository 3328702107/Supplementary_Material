import pickle
import numpy as np
import miditoolkit
import os
import math
from miditoolkit.midi import parser as mid_parser  
from miditoolkit.midi import containers as ct
import torch
from tqdm import tqdm

from .constants import (
    DEFAULT_DURATION_BINS,
    DEFAULT_PITCH_BINS,
    DEFAULT_POS_PER_QUARTER,
    DEFAULT_POSITION_BINS,
    DEFAULT_TEMPO_BINS,
    DEFAULT_VELOCITY_BINS
)

class Vocab(object):
    def __init__(self):
        ''' 
        initialize the REMI vocabulary settings
        '''

        # split each beat into 4 subbeats
        self.q_beat = DEFAULT_POS_PER_QUARTER

        # dictionary for matching token ID to name and the other way around.
        self.token2id = {}
        self.id2token = {}

        # midi pitch number : 1 ~ 127 (highest pitch) 
        self._pitch_bins = DEFAULT_PITCH_BINS

        # duration tokens 1~64 of self.q_beat
        self._duration_bins = DEFAULT_DURATION_BINS

        # velocity tokens 1~127
        self._velocity_bins =  DEFAULT_VELOCITY_BINS

        # tempo tokens 17~250 (the min of the tempo and the max of the tempo) #################################################################
        self._tempo_bins = DEFAULT_TEMPO_BINS

        # position(subbeat) tokens 0~15, indicate the relative position with in a bar
        self._position_bins = DEFAULT_POSITION_BINS

        # mode pattern can detecet the existance of mode and the type of mode
        # self._mode_pattern = MODE_PATTERN

        self.n_tokens = 0

        self.token_type_base = {}

        self.build_vocab()


    def build_vocab(self):
        self.token2id = {}
        self.id2token = {}

        self.n_tokens = 0

        self.token2id['padding'] = 0
        self.n_tokens += 1

        self.token2id['masking'] = 1
        self.n_tokens += 1

        # Create Note-on tokens:
        # Note-on
        for note_type in ['Normal']:  
            for i in self._pitch_bins:
                self.token2id[ 'Note-On_{}_{}'.format(note_type, i) ] = self.n_tokens
                self.n_tokens += 1

        # Create Note-Duration tokens
        # Note-Duration
        self.token_type_base['Note-Duration'] = self.n_tokens
        for duration in self._duration_bins:
            self.token2id[ 'Note-Duration_{}'.format(duration) ] = self.n_tokens
            self.n_tokens += 1
        
        # Create Note-Velocity tokens
        # Note-Velocity
        self.token_type_base['Note-Velocity'] = self.n_tokens
        for vel in self._velocity_bins:
            self.token2id[ 'Note-Velocity_{}'.format(vel) ] = self.n_tokens
            self.n_tokens += 1

        # Tempo
        self.token_type_base['Tempo'] = self.n_tokens
        for tmp in self._tempo_bins:
            self.token2id[ 'Tempo_{}'.format(tmp) ] = self.n_tokens
            self.n_tokens += 1

        # Positions
        self.token_type_base['Position'] = self.n_tokens
        for pos in self._position_bins:
            self.token2id[ 'Position_{}'.format(pos) ] = self.n_tokens
            self.n_tokens += 1

        # Bar
        self.token_type_base['Bar'] = self.n_tokens
        self.token2id[ 'Bar' ] = self.n_tokens
        self.n_tokens += 1


        for w , v in self.token2id.items():
            self.id2token[v] = w
        
        self.n_tokens = len(self.token2id)


    def midi2REMI(self, midi_path, quantize=True, verbose=False, bar_first=False):
        '''convert MIDI to tokens representation'''
        MIN_MEL_NOTES = 8
        midi_obj = mid_parser.MidiFile(midi_path)
        min_step = midi_obj.ticks_per_beat * 4 / 16
        
        if quantize:
            for i in range(len(midi_obj.instruments)):
                for n in range(len(midi_obj.instruments[i].notes)):
                    midi_obj.instruments[i].notes[n].start = int(int(midi_obj.instruments[i].notes[n].start / min_step) * min_step)           
                    midi_obj.instruments[i].notes[n].end = int(int(midi_obj.instruments[i].notes[n].end / min_step) * min_step)

        event_items = []
        midi_obj.instruments[0].notes = sorted(midi_obj.instruments[0].notes, key=lambda x: x.start)
        melody_notes = midi_obj.instruments[0].notes

        # Add Notes Event
        for t in melody_notes:
            event_items.append({
                "priority": 1,
                "priority_1": t.pitch,
                "start_tick": t.start,
                "obj_type": "Note-{}".format(midi_obj.instruments[0].name),
                "obj": t
            })
        
        # Add Tempos Event
        for t in midi_obj.tempo_changes:
            event_items.append({
                "priority": 0,
                "priority_1": 0,
                "start_tick": t.time,
                "obj_type": "Tempo",
                "obj": t
            })
        
        event_items = sorted(event_items, key=lambda x: (x["start_tick"], x["priority"], -x["priority_1"]))
        
        bar_group = []
        bar_ticks = midi_obj.ticks_per_beat * 4

        for bar_start_tick in range(0, event_items[-1]["start_tick"], bar_ticks):
            current_bar = []
            bar_objs = list(filter(lambda x: x["start_tick"] >= bar_start_tick and x["start_tick"] < bar_start_tick + bar_ticks, event_items))
            bar_objs.insert(0, {"start_tick": -1})
            current_bar.append("Bar")

            for i, obj in enumerate(bar_objs):
                if obj["start_tick"] == -1: continue
                if not obj["start_tick"] == bar_objs[i-1]["start_tick"]:
                    pos = (obj["start_tick"] - bar_start_tick) / midi_obj.ticks_per_beat * self.q_beat
                    pos_index = np.argmin(abs(pos - self._position_bins))
                    pos = self._position_bins[pos_index]
                    current_bar.append("Position_{}".format(pos))

                if obj["obj_type"].startswith("Note"):
                    current_bar.append("Note-On_Normal_{}".format(obj["obj"].pitch))
                    dur = (obj["obj"].end - obj["obj"].start) / midi_obj.ticks_per_beat * self.q_beat
                    dur_index = np.argmin(abs(dur - self._duration_bins))
                    dur = self._duration_bins[dur_index]
                    current_bar.append("Note-Duration_{}".format(dur))
                    vel_index = np.argmin(abs(obj["obj"].velocity - self._velocity_bins))
                    vel = self._velocity_bins[vel_index]
                    current_bar.append("Note-Velocity_{}".format(vel))

                elif obj["obj_type"].startswith("Tempo"):
                    tmp_index = np.argmin(abs(obj["obj"].tempo - self._tempo_bins))
                    tmp = self._tempo_bins[tmp_index]
                    current_bar.append(obj["obj_type"] + "_{}".format(tmp))

            bar_group.extend(current_bar)

        output_ids = [self.token2id[x] for x in bar_group]

        return output_ids



    from tqdm import tqdm  

    def REMI2MIDI(self, event_ids, save_path, verbose=False):
        # Create empty MIDI object
        new_mido_obj = mid_parser.MidiFile()
        # Set default BPM
        new_mido_obj.ticks_per_beat = 120

        # Create melody track
        music_tracks = {}
        music_tracks["Melody"] = ct.Instrument(program=0, is_drum=False, name='Melody')

        # All generated music is 4/4
        new_mido_obj.time_signature_changes.append(miditoolkit.TimeSignature(4, 4, 0))

        ticks_per_step = new_mido_obj.ticks_per_beat // self.q_beat  # Use integer division

        # Convert tokens from ID to string
        events = [self.id2token[x] for x in event_ids]

        # Parsing tokens
        last_tick = 0
        current_bar_anchor = 0
        idx = 0
        first_bar = True

        pbar = tqdm(total=len(events), desc="Processing events", unit="event", dynamic_ncols=True)
        
        while idx < len(events):
            try:
                if events[idx] == "Bar":
                    if first_bar:
                        current_bar_anchor = 0
                        first_bar = False
                    else:
                        current_bar_anchor += new_mido_obj.ticks_per_beat * 4
                    idx += 1
                elif events[idx].startswith("Position"):
                    pos = int(events[idx].split('_')[1])
                    last_tick = pos * ticks_per_step + current_bar_anchor
                    idx += 1
                elif events[idx].startswith("Tempo"):
                    tmp = int(events[idx].split('_')[1])
                    new_mido_obj.tempo_changes.append(ct.TempoChange(
                        tempo=tmp,
                        time=int(last_tick)  # Ensure last_tick is an integer
                    ))
                    idx += 1
                elif events[idx].startswith("Note"):
                    if events[idx].startswith("Note-On_Normal"):
                        if (idx + 2 < len(events) and 
                            events[idx + 1].startswith("Note-Duration") and 
                            events[idx + 2].startswith("Note-Velocity")):
                            
                            try:
                                pitch = int(events[idx].split("_")[2])  # Get pitch
                                velocity = int(events[idx + 2].split("_")[1])  # Get velocity
                                duration = int(events[idx + 1].split('_')[1])  # Get duration
                                
                                new_note = miditoolkit.Note(
                                    velocity=velocity,
                                    pitch=pitch,
                                    start=int(last_tick),  # Ensure start is an integer
                                    end=int(duration * ticks_per_step) + int(last_tick)  # Ensure end is an integer
                                )
                                music_tracks['Melody'].notes.append(new_note)
                                idx += 3  
                            except (ValueError, IndexError) as e:
                                print(f"Error parsing note: {events[idx]} - {e}")
                                idx += 1  # Skip this note if parsing fails
                        else:
                            idx += 1  # If no duration or velocity, move to the next event
                    else:
                        idx += 1  # Skip non Note-On_Normal events
                else:
                    idx += 1  # Skip other events that don't match known patterns
                
                pbar.update(1)
            
            except Exception as e:
                print(f"Unexpected error at idx {idx}: {e}")
                idx += 1  # Ensure idx increments even if an unknown error occurs
        

        pbar.close()

        # Add melody track to MIDI file
        new_mido_obj.instruments.append(music_tracks['Melody'])

        if verbose:
            print("Saving MIDI to ({})".format(save_path))

        # Ensure save_path is a complete file path
        if not save_path.endswith('.midi'):
            save_path += '.midi'

        # Save to disk
        new_mido_obj.dump(save_path)
