# Local model rules (Kindi / Inkling-2-Mini, Cline 4.1.x)
<!-- Place as .clinerules/cline-kindi.md directly under .clinerules (NOT in a subfolder: files in .clinerules/rules/ are listed but not sent). Start a new task after changing it. -->

## Output discipline
- Local model, about 10 tok/s: every token costs time. Plan in at most two sentences, then the tool call. No recap after tool results.
  This overrides the default "present your plan first, it may be long".

## Writing files (the editor tool rejects new_text / old_text over 6,000 characters)
- Keep every editor call under 4,000 characters (about 100 lines). Never discuss the limit.
- Create a file in chunks. The first call creates the file with new_text and ends with a marker line
  (`<!--NEXT-->` in HTML, `/* NEXT */` in CSS, `// NEXT` in code).
- Each later call: old_text = the marker line only, new_text = the next chunk + the marker line again.
- The last call replaces the marker with the final chunk and no marker. Do not use insert_line (it needs the line count).
- Never rewrite a whole existing file. Never write files with shell commands.
- Split big pages across files (index.html, styles.css, app.js), each written in chunks as above.

## Recovery
- Keep PROGRESS.md in the workspace root: one line per step, done/todo. Update it after each finished file.
- After the context is compacted, or when unsure what exists: read PROGRESS.md and list the files, then continue from the first todo. Do not restart the task.
