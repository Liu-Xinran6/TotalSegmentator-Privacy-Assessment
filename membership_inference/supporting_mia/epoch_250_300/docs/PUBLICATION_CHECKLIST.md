# Before making this repository public

The files have been organized for review, **not independently authorized for public release**. Begin with a **private repository**.

- [ ] Obtain clearance under the dataset license, relevant research approvals and institutional policies to share each **aggregate table and derived figure**.
- [ ] Confirm that no cell sizes or summary statistics inadvertently disclose restricted cohort attributes.
- [ ] Verify all aggregate CSV values against the corresponding **original private HPC summary files/logs**, not only against this draft package.
- [ ] Confirm that reconstructed analysis scripts can be released and that original authors and collaborators are properly credited.
- [ ] Verify whether the upstream framework/code used under Hannah's project has a redistributable license; **do not add the original third-party code without permission**.
- [ ] Check every committed file, figure metadata, Git commit message and git history for scan IDs, member lists, personal identifiers, absolute HPC account paths and secret tokens.
- [ ] Verify that **no** raw images, medical labels, per-scan score tables, checkpoints, split JSONs, logs or unauthorized datasets were added.
- [ ] Review the report's caveats: 102 scans not necessarily patients; reused splits; E250 post-hoc; white-box assumptions; no DP-SGD; no official pretrained TotalSegmentator claim.
- [ ] Select a suitable reuse license only after checking ownership of the analysis scripts, figure/data publication terms and applicable institutional requirements. No blanket license is asserted here.
- [ ] Keep the repository private until all the above have been reviewed and approved.

**Important:** `.gitignore` does not remove files that have already entered Git history. If an accidental sensitive commit occurs, stop publication and follow your organization's security/privacy procedures; simply deleting the file in a subsequent commit is insufficient.
