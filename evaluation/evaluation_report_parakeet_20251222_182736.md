# NVIDIA Parakeet-TDT-0.6B-v2 Fine-tuned Model Evaluation Report

**Model:** parakeet-finetuned
**Checkpoint:** /home/himanshu/DRDO/Speech2Text/NVIDIA/Finetuning/nemo_experiments/Speech_To_Text_Finetuning_parakeetv2/2025-12-22_17-32-22/checkpoints/Speech_To_Text_Finetuning_parakeetv2.nemo
**Date:** 2025-12-22 18:27:36
**Device:** cuda

## Dataset Information

- Total Samples: 364
- Successful Transcriptions: 364
- Failed Transcriptions: 0

## Performance Metrics

| Metric | Score |
|--------|-------|
| WER (Word Error Rate) | 3.33% |
| CER (Character Error Rate) | 1.43% |
| MER (Match Error Rate) | 3.28% |
| WIL (Word Information Lost) | 4.99% |
| WIP (Word Information Preserved) | 95.01% |

## Timing Statistics

- Model Load Time: 9.46 seconds
- Total Audio Duration: 5152.29 seconds (85.87 minutes)
- Total Transcription Time: 18.81 seconds (0.31 minutes)
- Real-Time Factor (RTF): 0.0037
- Average Time per File: 0.052 seconds

## Top 5 Best Results (Lowest WER)

### 1.wav
- **WER:** 0.00% | **CER:** 0.00%
- **Reference:** emergency medical teams are positioned at sector bravo expect multiple casualties from artillery shrapnel prepare for rapid evacuation
- **Hypothesis:** emergency medical teams are positioned at sector bravo expect multiple casualties from artillery shrapnel prepare for rapid evacuation

### 2.wav
- **WER:** 0.00% | **CER:** 0.00%
- **Reference:** mineclearing teams advance toward sector echo confirm clearing routes for armor to pass through prioritize at mines
- **Hypothesis:** mineclearing teams advance toward sector echo confirm clearing routes for armor to pass through prioritize at mines

### 3.wav
- **WER:** 0.00% | **CER:** 0.00%
- **Reference:** infantry units advance to sector alpha and secure the area expect heavy resistance from enemy infantry and minefields
- **Hypothesis:** infantry units advance to sector alpha and secure the area expect heavy resistance from enemy infantry and minefields

### 4.wav
- **WER:** 0.00% | **CER:** 0.00%
- **Reference:** antitank teams engage enemy armor spotted near sector echo use heat rounds to neutralize the threat report on progress
- **Hypothesis:** antitank teams engage enemy armor spotted near sector echo use heat rounds to neutralize the threat report on progress

### 5.wav
- **WER:** 0.00% | **CER:** 0.00%
- **Reference:** special operations team engage with enemy supply convoy at sector delta primary target ammunition trucks secure the area after completion
- **Hypothesis:** special operations team engage with enemy supply convoy at sector delta primary target ammunition trucks secure the area after completion

## Top 5 Worst Results (Highest WER)

### 1851.wav
- **WER:** 26.32% | **CER:** 17.91%
- **Reference:** sir one two battalion will launch the assault on kigali in three parts commando platoon will secure the flats by two three three zero and demolish the berm bridge engineer friendly by zero zero three zero to cut enemy reinforcement then a and b coy will take kigali north and east by zero one three zero d coy will attack kigali west by zero two four five supported by c coy in reserve we expect anti tank guideline missiles anti tank hostile and minefields hence we re coordinating with engineers
- **Hypothesis:** Sir, trial battalion will launch the assault on Kigli in three parts. Commando platoon will secure the flats by 2330 and demolish the berm bridge by zero zero three hours to cut enemy reinforcement. Then A and Boi will take Kigli north east by zero one three and D Koi will attack Kigli west by zero two forty five. supported by C Koi in reserve. We expect antitank guideline missiles and minefields, hence we are coordinating with engineers.

### 1850.wav
- **WER:** 25.00% | **CER:** 27.20%
- **Reference:** let s begin our mission is clear by zero seven zero zero hours on one one feb we capture paris infantry hostile kigali infantry hostile anti tank hostile and establish our pivot at mahe plains this sets the stage for six three bde to isolate london and ulm 
- **Hypothesis:** let s begin our mission is clear by zero seven zero zero zero hours on eleven feb we capture paris kigali and establish our pivot at mahe plains this sets the stage for sixty three brigade to isolate london and ulm

### 35.wav
- **WER:** 23.53% | **CER:** 6.32%
- **Reference:** surfacetoair teams we have got hostile uavs in the air near sector alpha engage after positive id
- **Hypothesis:** surface to air teams we have got hostile uavs in the air near sector alpha engage with positive id

### 1875.wav
- **WER:** 22.22% | **CER:** 1.89%
- **Reference:** mine clearing flails on standby sweep to begin on south west approach to kigali immediately after phase one
- **Hypothesis:** mineclearing flails on standby sweep to begin on southwest approach to kigali immediately after phase one

### 1880.wav
- **WER:** 21.28% | **CER:** 15.95%
- **Reference:** sam detachments and manpads teams are deployed to cover sectors around kigali and mahe plains we have identified hostile aviation assets including rotary wing rotary wing hostile and fixed wing aircraft fixed wing hostile neutral and unidentified aerial traffic is being tracked via radar surveillance dome
- **Hypothesis:** sam detachments and man badge teams are deployed to cover sector around kigali and mair plains we have identified hostile aviation assets including rotary wing and fixed wing aircraft neutral and unidentified aerial traffic is being tracked by radar surveillance dome

## All Predictions with WER > 20%

Total samples with WER > 20%: 7

### 1851.wav
- **WER:** 26.32% | **CER:** 17.91%
- **Reference:** sir one two battalion will launch the assault on kigali in three parts commando platoon will secure the flats by two three three zero and demolish the berm bridge engineer friendly by zero zero three zero to cut enemy reinforcement then a and b coy will take kigali north and east by zero one three zero d coy will attack kigali west by zero two four five supported by c coy in reserve we expect anti tank guideline missiles anti tank hostile and minefields hence we re coordinating with engineers
- **Hypothesis:** Sir, trial battalion will launch the assault on Kigli in three parts. Commando platoon will secure the flats by 2330 and demolish the berm bridge by zero zero three hours to cut enemy reinforcement. Then A and Boi will take Kigli north east by zero one three and D Koi will attack Kigli west by zero two forty five. supported by C Koi in reserve. We expect antitank guideline missiles and minefields, hence we are coordinating with engineers.
- **Reference (normalized):** sir one two battalion wi will launch the assault on kigali in three part commando platoon wi will secu are the flat by two three three zero and demolish the berm bridge engineer friendly by zero zero three zero to cut enemy reinforcement then a and b coy wi will take kigali north and east by zero one three zero d coy wi will attack kigali west by zero two four five supported by c coy in reserve we expect anti tank guideline missile anti tank hostile and minefield hence we are coordinating with engineers
- **Hypothesis (normalized):** sir trial battalion wi will launch the assault on kigli in three part commando platoon wi will secu are the flat by 2330 and demolish the berm bridge by zero zero three hour to cut enemy reinforcement then a and boi wi will take kigli north east by zero one three and d koi wi will attack kigli west by zero two forty five supported by c koi in reserve we expect antitank guideline missile and minefield hence we a are coordinating with engineers

### 1850.wav
- **WER:** 25.00% | **CER:** 27.20%
- **Reference:** let s begin our mission is clear by zero seven zero zero hours on one one feb we capture paris infantry hostile kigali infantry hostile anti tank hostile and establish our pivot at mahe plains this sets the stage for six three bde to isolate london and ulm 
- **Hypothesis:** let s begin our mission is clear by zero seven zero zero zero hours on eleven feb we capture paris kigali and establish our pivot at mahe plains this sets the stage for sixty three brigade to isolate london and ulm
- **Reference (normalized):** let begin our mission i clear by zero seven zero zero hour on one one feb we captu are pari infantry hostile kigali infantry hostile anti tank hostile and establish our pivot at mahe plain thi set the stage for six three bde to isolate london and ulm
- **Hypothesis (normalized):** let begin our mission i clear by zero seven zero zero zero hour on eleven feb we captu are pari kigali and establish our pivot at mahe plain thi set the stage for sixty three brigade to isolate london and ulm

### 35.wav
- **WER:** 23.53% | **CER:** 6.32%
- **Reference:** surfacetoair teams we have got hostile uavs in the air near sector alpha engage after positive id
- **Hypothesis:** surface to air teams we have got hostile uavs in the air near sector alpha engage with positive id
- **Reference (normalized):** surfacetoair team we have got hostile uav in the air near sector alpha engage after positive id
- **Hypothesis (normalized):** surface to air team we have got hostile uav in the air near sector alpha engage with positive id

### 1875.wav
- **WER:** 22.22% | **CER:** 1.89%
- **Reference:** mine clearing flails on standby sweep to begin on south west approach to kigali immediately after phase one
- **Hypothesis:** mineclearing flails on standby sweep to begin on southwest approach to kigali immediately after phase one
- **Reference (normalized):** mine clearing flail on standby sweep to begin on south west approach to kigali immediately after phase one
- **Hypothesis (normalized):** mineclearing flail on standby sweep to begin on southwest approach to kigali immediately after phase one

### 1880.wav
- **WER:** 21.28% | **CER:** 15.95%
- **Reference:** sam detachments and manpads teams are deployed to cover sectors around kigali and mahe plains we have identified hostile aviation assets including rotary wing rotary wing hostile and fixed wing aircraft fixed wing hostile neutral and unidentified aerial traffic is being tracked via radar surveillance dome
- **Hypothesis:** sam detachments and man badge teams are deployed to cover sector around kigali and mair plains we have identified hostile aviation assets including rotary wing and fixed wing aircraft neutral and unidentified aerial traffic is being tracked by radar surveillance dome
- **Reference (normalized):** sam detachment and manpad team a are deployed to cover sector around kigali and mahe plain we have identified hostile aviation asset including rotary wing rotary wing hostile and fixed wing aircraft fixed wing hostile neutral and unidentified aerial traffic i being tracked via radar surveillance dome
- **Hypothesis (normalized):** sam detachment and man badge team a are deployed to cover sector around kigali and mair plain we have identified hostile aviation asset including rotary wing and fixed wing aircraft neutral and unidentified aerial traffic i being tracked by radar surveillance dome

### 1858.wav
- **WER:** 21.05% | **CER:** 5.05%
- **Reference:** mine clearing units are ready we will mark cleared paths for armour and infantry after phase one
- **Hypothesis:** mineclearing units are ready we'll mark cleared paths for armor and infantry after phase one
- **Reference (normalized):** mine clearing unit a are ready we wi will mark cleared path for armour and infantry after phase one
- **Hypothesis (normalized):** mineclearing unit a are ready we will mark cleared path for armor and infantry after phase one

### 1861.wav
- **WER:** 20.83% | **CER:** 6.47%
- **Reference:** sir our scouts report signs of enemy movement west of kigali requesting clearance for a coy to deploy observation posts along ridge line alpha
- **Hypothesis:** sir a scout report signs of enemy movement west of kigali requesting clearance for equi to deploy observation posts along ridgeline alpha
- **Reference (normalized):** sir our scout report sign of enemy movement west of kigali requesting clearance for a coy to deploy observation post along ridge line alpha
- **Hypothesis (normalized):** sir a scout report sign of enemy movement west of kigali requesting clearance for equi to deploy observation post along ridgeline alpha

