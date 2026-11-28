# Labelling guide: what is a person box

One class: **person**. The goal is that two people labelling the same frame draw the same boxes. When unsure, follow the rule here, not your feeling in the moment; when a rule is missing, add it here before going on.

## The box

- Draw the box around **the visible part of the person**: from the top of the head to the lowest visible point (feet, or the frame edge), and from the left-most to the right-most visible point (arms, bag held in hand).
- Tight: no more than a few pixels of background on each side.
- From above, a person is often mostly head and shoulders. That is still a full person box: draw around what you see.
- Include what the person carries or wears (bag, backpack, umbrella held over the head). Do not include a trolley or bike that is pushed beside them.

## Partly hidden people (occlusion)

- If **any recognisable part** of a person is visible (head, shoulders, a leg clearly belonging to someone), draw a box around **the visible part only**. Do not guess where the hidden part is.
- If only a hand or a piece of clothing is visible and you could not say it is a person without the video, **do not** box it.
- Two people overlapping: two boxes. The boxes may overlap.

This is the own-data version of the MOT17 rule, where boxes below 25 % visibility are dropped (docs/decisions.md D-03). Here there is no visibility number, so the rule is "recognisable as a person from this frame alone".

## Frame edges

- A person cut by the edge of the frame gets a box up to the edge, if the visible part is recognisable as a person (same rule as above).
- A box never goes outside the image.

## Not a person

- Reflections in glass or mirrors, people on posters or screens, mannequins: no box. (MOT17 calls these "distractors" and does not count them either.)
- Shadows: no box.

## Empty frames

A frame with nobody in it is submitted with no boxes. It tells the model what an empty doorway looks like, which is half of what a counter must get right.

## Quality check before export

- Go through the frames once more, quickly, only looking for missed people. Missed people are the most common labelling error, and they look like false alarms of the model later.
- Count: the number of boxes in a few frames should match the number of people you remember in the scene.
- Write the time it took in `docs/journal/` (it is a real number for "what does labelling cost").

## Privacy

Frames show real people and stay in `data/` (not committed). Only 5 to 10 frames are committed, blurred, as test fixtures; check them by eye before committing.
