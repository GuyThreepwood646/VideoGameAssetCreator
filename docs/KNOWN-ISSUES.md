# Known issues

These are rough edges we already know about. Each line says what happens and what to do instead.

## Testing so far

- **Tested on one PC only.** It has two NVIDIA cards (10 GB and 12 GB) and 96 GB of RAM. A single card and 32 GB of RAM have not been tested, so they may fail. If they do, please report it.

## Building (step 3)

- **Very busy pictures can run out of graphics memory in step 3.** A picture with many thin loose pieces, such as a pile of papers, can still fail after the retry. Use a simpler picture.
- **A building can come out with see-through holes in a wall or the roof.** It happens on some builds and not others. Step 3 warns when it finds holes that show the inside, but it can miss a few. An open lookout or railing can also set that warning off with nothing wrong. Look at the model from every side; if you see holes, build step 3 again with another seed.

## Touch up

- **Push in on a thin part can leave a small kink.** Many taps on the same thin part make a dent that can kink. Tap less, or undo and go lighter.
- **Describe a change can leave a rough edge.** The edited area can show a rough edge where it meets the rest of the surface. Mark a smaller area, or try again.

## Refine

- **Mark an area can frame the marked part wrongly.** The framing of the marked area in step 2 can be off. Check the picture before you apply it, and mark again if it is wrong.

## Paint after a rebuild

- **Earlier paint is not replayed onto a rebuilt model.** After the 3D model is rebuilt, the paint you put on before is not carried over. Paint again on the new model.

## Glow

- **Glow can miss a light or glow wrongly.** On buildings and other objects a light can be missed or light one side only, or something that is not a light can glow. Check it in the app before you export.

## Even light

- **A face can keep a little of its own side shading.** With **Even out the light in the colours** on, one side of a face can stay slightly darker. Touch it up with paint if it matters.

## Unity

- **Hover and library hair have not been checked in a Unity project.** They may not show as expected in Unity yet. Test them in your own project before you rely on them.
