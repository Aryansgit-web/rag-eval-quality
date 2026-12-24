# Failure examples (final, config 256/0.125/5)

Pick 3-5 of these for the write-up and fill in the diagnosis line yourself.

## Retrieval miss: no gold passage in the top-k (7 cases)

### s18 (single, chunk 256, overlap 0.125, k 5)
- **Question:** On what date did Juno enter orbit around Jupiter?
- **Gold answer:** July 5, 2016 (UTC), into a polar orbit
- **Model answer:** Juno entered orbit around Jupiter on July 5 2016 (at 03:53 UTC)【1】.
- **Retrieved:** Juno (spacecraft) (0.93); Juno (spacecraft) (0.92); Juno (spacecraft) (0.92); Juno (spacecraft) (0.92); Juno (spacecraft) (0.91)
- **Grade:** correct (The model accurately identified the date Juno entered orbit around Jupiter as July 5, 2016, matching the gold answer.)
- **Diagnosis:** _TODO (retrieval? chunking? prompt? model? judge error?)_

### m07 (multi_hop, chunk 256, overlap 0.125, k 5)
- **Question:** Which spacecraft reached Jupiter first, Galileo or Juno, and roughly how many years earlier?
- **Gold answer:** Galileo, about 20.5 years earlier (December 7, 1995 vs July 5, 2016)
- **Model answer:** NOT FOUND
- **Retrieved:** Juno (spacecraft) (0.92); Juno (spacecraft) (0.92); Juno (spacecraft) (0.92); Juno (spacecraft) (0.91); Juno (spacecraft) (0.91)
- **Diagnosis:** _TODO (retrieval? chunking? prompt? model? judge error?)_

## Multi-hop: only some of the needed passages were retrieved (5 cases)

### m01 (multi_hop, chunk 256, overlap 0.125, k 5)
- **Question:** How much time passed between the launch of Sputnik 1 and the launch of Vostok 1?
- **Gold answer:** About 3.5 years (4 October 1957 to 12 April 1961)
- **Model answer:** NOT FOUND
- **Retrieved:** Sputnik 1 (0.91, gold); Vostok 1 (0.91); Vostok 1 (0.89); Sputnik 1 (0.89); Vostok 1 (0.89)
- **Diagnosis:** _TODO (retrieval? chunking? prompt? model? judge error?)_

### m03 (multi_hop, chunk 256, overlap 0.125, k 5)
- **Question:** Was the Hubble Space Telescope already in space when Cassini–Huygens was launched?
- **Gold answer:** Yes: Hubble launched April 24, 1990; Cassini–Huygens launched October 15, 1997
- **Model answer:** NOT FOUND
- **Retrieved:** Cassini–Huygens (0.90); Cassini–Huygens (0.90); Cassini–Huygens (0.90, gold); Cassini–Huygens (0.90); Cassini–Huygens (0.90)
- **Diagnosis:** _TODO (retrieval? chunking? prompt? model? judge error?)_

## Unfaithful: answer contains claims the context does not support (3 cases)

### m02 (multi_hop, chunk 256, overlap 0.125, k 5)
- **Question:** The helicopter that made the first powered flight on another planet was carried by which rover, and in which crater did that rover land?
- **Gold answer:** Perseverance; Jezero crater
- **Model answer:** The helicopter Ingenuity, which performed the first powered flight on another planet, was carried by the Perseverance rover, which landed in Jezero Crater【2】【3】
- **Retrieved:** Curiosity (rover) (0.87); Perseverance (rover) (0.87); Perseverance (rover) (0.86, gold); Curiosity (rover) (0.86); Perseverance (rover) (0.86)
- **Unsupported claim:** Ingenuity was carried by the Perseverance rover. (judge: The context does not state that Ingenuity was carried by the Perseverance rover.)
- **Grade:** correct (The model correctly identified the rover as Perseverance and the crater as Jezero crater.)
- **Diagnosis:** _TODO (retrieval? chunking? prompt? model? judge error?)_

### s19 (single, chunk 256, overlap 0.125, k 5)
- **Question:** Why was the Galileo spacecraft deliberately crashed into Jupiter?
- **Gold answer:** To prevent forward contamination of possible life on Jupiter's moon Europa
- **Model answer:** The Galileo spacecraft was deliberately crashed into Jupiter to avoid contaminating Jupiter’s moons—especially Europa—with any Earth microbes that might have survived on the probe. [1][2]
- **Retrieved:** Galileo (spacecraft) (0.90, gold); Galileo (spacecraft) (0.89); Galileo (spacecraft) (0.88); Galileo (spacecraft) (0.88); Galileo (spacecraft) (0.87)
- **Unsupported claim:** The crash was performed to avoid contaminating Jupiter’s moons with Earth microbes. (judge: Context states it was to prevent forward contamination of possible life of Jupiter's moon Europa, but does not mention 'Earth microbes'.)
- **Unsupported claim:** Europa was a primary moon of concern for contamination. (judge: Context mentions preventing forward contamination of possible life of Jupiter's moon Europa, but does not describe it as a 'primary moon of concern'.)
- **Unsupported claim:** The Earth microbes might have survived on the probe. (judge: The context does not mention Earth microbes surviving on the probe.)
- **Grade:** correct (The model accurately identifies that the Galileo spacecraft was crashed into Jupiter to prevent contamination of its moons, specifically mentioning Europa and Earth microbes, which matches the gold answer.)
- **Diagnosis:** _TODO (retrieval? chunking? prompt? model? judge error?)_

## Wrong answer even though the gold passage was retrieved (0 cases)

## Said NOT FOUND although the gold passage was retrieved (3 cases)

### m01 (multi_hop, chunk 256, overlap 0.125, k 5)
- **Question:** How much time passed between the launch of Sputnik 1 and the launch of Vostok 1?
- **Gold answer:** About 3.5 years (4 October 1957 to 12 April 1961)
- **Model answer:** NOT FOUND
- **Retrieved:** Sputnik 1 (0.91, gold); Vostok 1 (0.91); Vostok 1 (0.89); Sputnik 1 (0.89); Vostok 1 (0.89)
- **Diagnosis:** _TODO (retrieval? chunking? prompt? model? judge error?)_

### m06 (multi_hop, chunk 256, overlap 0.125, k 5)
- **Question:** How many years apart did the Viking 1 lander and the Curiosity rover land on Mars?
- **Gold answer:** About 36 years (July 20, 1976 to August 6, 2012)
- **Model answer:** NOT FOUND
- **Retrieved:** Viking 1 (0.91, gold); Viking 1 (0.90); Viking 1 (0.89); Viking 1 (0.89); Viking 1 (0.89)
- **Diagnosis:** _TODO (retrieval? chunking? prompt? model? judge error?)_

## Answered a question the corpus cannot answer (0 cases)
