function [signals, labels] = nacitaj_robot_data(filename)
% Nacita LP1 alebo LP4. Vystup: signals (15 x 6 x N), labels (N x 1).

fid = fopen(filename, 'r');
if fid == -1
    error('Subor sa nepodarilo otvorit.');
end
cleanup = onCleanup(@() fclose(fid));

signals = zeros(15, 6, 0);
labels = strings(0, 1);

while true
    line = fgetl(fid);
    if ~ischar(line)
        break;
    end
    line = strtrim(line);
    if isempty(line)
        continue;
    end

    S = zeros(15, 6);
    for k = 1:15
        dataLine = fgetl(fid);
        if ~ischar(dataLine)
            error('Neuplna sekvencia v subore.');
        end
        values = sscanf(dataLine, '%f')';
        if numel(values) ~= 6
            error('Kazda vzorka musi obsahovat sest hodnot.');
        end
        S(k, :) = values;
    end
    signals(:, :, end + 1) = S;
    labels(end + 1, 1) = string(line);
end
end
