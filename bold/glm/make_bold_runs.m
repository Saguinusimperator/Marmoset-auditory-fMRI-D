function runs = make_bold_runs(session_dir, all_run_ids, selected_run_ids, onset_file)
% Map explicit run IDs to onset cells and the original Results/<run> layout.
events = load(onset_file, 'onset_time');
assert(numel(events.onset_time) == numel(all_run_ids), 'Pair the onset cells with all_run_ids in their original order.');
[found, positions] = ismember(selected_run_ids, all_run_ids);
assert(all(found), 'Every selected run must occur in all_run_ids.');
for k = 1:numel(selected_run_ids)
    folder = fullfile(session_dir, 'Results', sprintf('%02d',selected_run_ids(k)));
    runs(k).run_id = selected_run_ids(k); %#ok<AGROW>
    runs(k).epi_file = fullfile(folder, 'new_sncrmt2dseq.nii');
    runs(k).nuisance_file = fullfile(folder, 'Multi_Regessor.txt');
    runs(k).onsets = events.onset_time{positions(k)};
    runs(k).eye_included = false;
end
end
