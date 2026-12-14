A random PDF is picked from json and random Text is picked from it now when for that random text 2 nearest neighbour is found and then question and ans is preapred out of it.
The PDFs aren't drawn independently each time. The script shuffles the whole PDF list once, then takes PDFs in that order, so no PDF repeats until all 100 have been used. For 50 questions, that means 50 different PDFs.
The question goes through a quality step before the answer is written:
a question is written from the 3 chunks;
the critic scores it, and it's rewritten if the score is below 0.7;
it's evolved once to make it harder;
then the expected answer is written from the same 3 chunks.