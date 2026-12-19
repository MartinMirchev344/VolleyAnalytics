import { Checkbox, Table, TextInput } from "@mantine/core";
import { notifications } from "@mantine/notifications";

import type { Schemas } from "../api/client";

type Props = {
  roster: Schemas["RosterEntry"][];
  onChange: (jersey: number, change: Schemas["PlayerChange"]) => void;
  /** Allow changing a player's jersey number (their touches stay theirs). */
  editNumbers?: boolean;
  label?: string;
};

/** The followed team's players: names, liberos and, optionally, jersey numbers. */
export function RosterTable({ roster, onChange, editNumbers = false, label = "Roster" }: Props) {
  return (
    <Table withTableBorder fz="sm" verticalSpacing={4} maw={600} aria-label={label}>
      <Table.Thead>
        <Table.Tr>
          <Table.Th w={editNumbers ? 80 : 50}>#</Table.Th>
          <Table.Th>Name (optional)</Table.Th>
          <Table.Th w={70}>Libero</Table.Th>
          <Table.Th w={80} ta="right">
            Touches
          </Table.Th>
        </Table.Tr>
      </Table.Thead>
      <Table.Tbody>
        {roster.map((player) => (
          // The key holds the saved values, so the fields start over after each save.
          <Table.Tr key={`${player.jersey_number}-${player.name ?? ""}`}>
            <Table.Td ff="monospace">
              {editNumbers ? (
                <TextInput
                  size="xs"
                  w={56}
                  aria-label={`Number of #${player.jersey_number}`}
                  defaultValue={String(player.jersey_number)}
                  inputMode="numeric"
                  maxLength={2}
                  onKeyDown={(event) => {
                    if (event.key === "Enter") event.currentTarget.blur();
                  }}
                  onBlur={(event) => {
                    const text = event.currentTarget.value.trim();
                    if (text === String(player.jersey_number)) return;
                    if (!/^\d{1,2}$/.test(text)) {
                      event.currentTarget.value = String(player.jersey_number);
                      notifications.show({ color: "red", title: "Not a jersey number", message: "Use 0 to 99." });
                      return;
                    }
                    onChange(player.jersey_number, { number: Number(text) });
                  }}
                />
              ) : (
                player.jersey_number
              )}
            </Table.Td>
            <Table.Td>
              <TextInput
                size="xs"
                aria-label={`Name of #${player.jersey_number}`}
                placeholder={`#${player.jersey_number}`}
                defaultValue={player.name ?? ""}
                maxLength={200}
                onKeyDown={(event) => {
                  if (event.key === "Enter") event.currentTarget.blur();
                }}
                onBlur={(event) => {
                  const name = event.currentTarget.value.trim();
                  if (name !== (player.name ?? "")) onChange(player.jersey_number, { name });
                }}
              />
            </Table.Td>
            <Table.Td>
              <Checkbox
                aria-label={`#${player.jersey_number} is a libero`}
                checked={player.libero}
                onChange={(event) => onChange(player.jersey_number, { libero: event.currentTarget.checked })}
              />
            </Table.Td>
            <Table.Td ta="right" ff="monospace">
              {player.touches}
            </Table.Td>
          </Table.Tr>
        ))}
      </Table.Tbody>
    </Table>
  );
}
