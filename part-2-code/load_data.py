import os, random, re, string
from collections import Counter
from tqdm import tqdm
import pickle

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

import nltk
nltk.download('punkt')
from transformers import T5TokenizerFast
import torch

PAD_IDX = 0

class T5Dataset(Dataset):

    def __init__(self, data_folder, split, use_augmentation=False):
        '''
        Skeleton for the class for performing data processing for the T5 model.

        Some tips for implementation:
            * You should be using the 'google-t5/t5-small' tokenizer checkpoint to tokenize both
              the encoder and decoder output. 
            * You want to provide the decoder some beginning of sentence token. Any extra-id on the
              T5Tokenizer should serve that purpose.
            * Class behavior should be different on the test set.
        '''
        self.split = split
        self.use_augmentation = use_augmentation
        self.tokenizer = T5TokenizerFast.from_pretrained('google-t5/t5-small')
        self.data = self.process_data(data_folder, split, self.tokenizer)

    def process_data(self, data_folder, split, tokenizer):
        # Load natural language queries
        nl_file = os.path.join(data_folder, f'{split}.nl')
        nl_queries = load_lines(nl_file)
        
        # Simple schema with table structures - proven to work
        schema_info = "Schema: flight(flight_id, from_airport, to_airport, departure_time, arrival_time, airline_code, stops, connections), airport(airport_code, airport_name, airport_location), airport_service(airport_code, city_code), city(city_code, city_name, state_code), airline(airline_code, airline_name), fare(fare_id, from_airport, to_airport, round_trip_cost, fare_airline), ground_service(city_code, transport_type). "
        
        data = []
        
        if split != 'test':
            # Load SQL queries for train and dev
            sql_file = os.path.join(data_folder, f'{split}.sql')
            sql_queries = load_lines(sql_file)
            
            for nl, sql in zip(nl_queries, sql_queries):
                # Tokenize input (natural language) with task prefix AND schema
                # Adding schema helps the model understand table relationships
                nl_with_context = f"{schema_info}translate English to SQL: {nl}"
                encoder_input = tokenizer(nl_with_context, return_tensors='pt', add_special_tokens=True)
                encoder_ids = encoder_input['input_ids'].squeeze(0)
                encoder_mask = encoder_input['attention_mask'].squeeze(0)
                
                # Tokenize output (SQL) for decoder
                # Add special token for decoder start (using extra_id_0 as BOS token)
                decoder_input = tokenizer(sql, return_tensors='pt', add_special_tokens=True)
                decoder_ids = decoder_input['input_ids'].squeeze(0)
                
                data.append({
                    'encoder_ids': encoder_ids,
                    'encoder_mask': encoder_mask,
                    'decoder_ids': decoder_ids,
                })
                
                # Data augmentation for training set only (and only if enabled)
                if split == 'train' and self.use_augmentation:
                    # Add augmented version with alternative phrasing
                    aug_nl = self.augment_query(nl)
                    if aug_nl and aug_nl != nl:
                        nl_with_context_aug = f"{schema_info}translate English to SQL: {aug_nl}"
                        encoder_input_aug = tokenizer(nl_with_context_aug, return_tensors='pt', add_special_tokens=True)
                        encoder_ids_aug = encoder_input_aug['input_ids'].squeeze(0)
                        encoder_mask_aug = encoder_input_aug['attention_mask'].squeeze(0)
                        
                        data.append({
                            'encoder_ids': encoder_ids_aug,
                            'encoder_mask': encoder_mask_aug,
                            'decoder_ids': decoder_ids,  # Same SQL output
                        })
        else:
            # For test set, only have natural language queries
            for nl in nl_queries:
                nl_with_context = f"{schema_info}translate English to SQL: {nl}"
                encoder_input = tokenizer(nl_with_context, return_tensors='pt', add_special_tokens=True)
                encoder_ids = encoder_input['input_ids'].squeeze(0)
                encoder_mask = encoder_input['attention_mask'].squeeze(0)
                
                data.append({
                    'encoder_ids': encoder_ids,
                    'encoder_mask': encoder_mask,
                })
        
        return data
    
    def augment_query(self, nl_query):
        """
        Augment natural language query with SQL-aware transformations.
        Returns augmented query or None if augmentation not applicable.
        """
        augmentations = []
        nl_lower = nl_query.lower()
        
        # Strategy 1: Swap "from X to Y" to "to Y from X"
        if ' from ' in nl_lower and ' to ' in nl_lower:
            parts = nl_lower.split(' from ', 1)
            if len(parts) == 2 and ' to ' in parts[1]:
                from_to_parts = parts[1].split(' to ', 1)
                if len(from_to_parts) == 2:
                    aug = parts[0] + ' to ' + from_to_parts[1] + ' from ' + from_to_parts[0]
                    augmentations.append(aug)
        
        # Strategy 2: Replace question words
        replacements = {
            'show me': 'list',
            'list': 'show me',
            'what are': 'list',
            'give me': 'show',
            'tell me': 'what are',
            'find': 'show me',
            'display': 'list',
            'which': 'what',
        }
        for old, new in replacements.items():
            if nl_lower.startswith(old + ' '):
                aug = new + nl_query[len(old):]
                augmentations.append(aug)
        
        # Strategy 3: Add/remove determiners
        if nl_lower.startswith('the '):
            augmentations.append(nl_query[4:])
        elif not nl_lower.startswith(('the ', 'a ', 'an ')):
            augmentations.append('the ' + nl_query)
        
        # Strategy 4: Plural/singular variations
        city_variations = [
            ('cities', 'city'),
            ('flights', 'flight'),
            ('airports', 'airport'),
            ('airlines', 'airline'),
        ]
        for plural, singular in city_variations:
            if ' ' + plural in nl_lower:
                aug = nl_query.lower().replace(' ' + plural, ' ' + singular)
                augmentations.append(aug)
            elif ' ' + singular in nl_lower:
                aug = nl_query.lower().replace(' ' + singular, ' ' + plural)
                augmentations.append(aug)
        
        # Strategy 5: Time expression variations
        time_replacements = {
            'in the morning': 'before noon',
            'before noon': 'in the morning',
            'in the afternoon': 'after noon',
            'after noon': 'in the afternoon',
            'at night': 'in the evening',
        }
        for old, new in time_replacements.items():
            if old in nl_lower:
                aug = nl_query.lower().replace(old, new)
                augmentations.append(aug)
        
        # Return random augmentation if available
        if augmentations:
            return random.choice(augmentations)
        return None
    
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

def normal_collate_fn(batch):
    '''
    Collation function to perform dynamic padding for training and evaluation with the
    development or validation set.

    Inputs:
        * batch (List[Any]): batch is a list of length batch_size, where each index contains what
                             the dataset __getitem__ function returns.

    Returns: To be compatible with the provided training loop, you should be returning
        * encoder_ids: The input ids of shape BxT to be fed into the T5 encoder.
        * encoder_mask: Mask of shape BxT associated with padding tokens in the encoder input
        * decoder_inputs: Decoder input ids of shape BxT' to be fed into T5 decoder.
        * decoder_targets: The target tokens with which to train the decoder (the tokens following each decoder input)
        * initial_decoder_inputs: The very first input token to be decoder (only to be used in evaluation)
    '''
    # Extract tensors from batch
    encoder_ids_list = [item['encoder_ids'] for item in batch]
    encoder_mask_list = [item['encoder_mask'] for item in batch]
    decoder_ids_list = [item['decoder_ids'] for item in batch]
    
    # Pad encoder inputs
    encoder_ids = pad_sequence(encoder_ids_list, batch_first=True, padding_value=PAD_IDX)
    encoder_mask = pad_sequence(encoder_mask_list, batch_first=True, padding_value=0)
    
    # For decoder, we need to create input and target sequences
    # Decoder input: prepend with pad token (T5 uses pad as decoder start)
    # Decoder target: the actual sequence
    decoder_inputs_list = []
    decoder_targets_list = []
    initial_decoder_inputs = []
    
    for decoder_ids in decoder_ids_list:
        # The decoder input should start with pad token (T5 convention)
        # Decoder input is the sequence shifted right
        decoder_input = torch.cat([torch.tensor([PAD_IDX]), decoder_ids[:-1]])
        decoder_inputs_list.append(decoder_input)
        
        # Decoder target is the original sequence
        decoder_targets_list.append(decoder_ids)
        
        # Initial decoder input for generation (just the pad token)
        initial_decoder_inputs.append(torch.tensor([PAD_IDX]))
    
    # Pad decoder sequences
    decoder_inputs = pad_sequence(decoder_inputs_list, batch_first=True, padding_value=PAD_IDX)
    decoder_targets = pad_sequence(decoder_targets_list, batch_first=True, padding_value=PAD_IDX)
    initial_decoder_inputs = torch.stack(initial_decoder_inputs)
    
    return encoder_ids, encoder_mask, decoder_inputs, decoder_targets, initial_decoder_inputs

def test_collate_fn(batch):
    '''
    Collation function to perform dynamic padding for inference on the test set.

    Inputs:
        * batch (List[Any]): batch is a list of length batch_size, where each index contains what
                             the dataset __getitem__ function returns.

    Recommended returns: 
        * encoder_ids: The input ids of shape BxT to be fed into the T5 encoder.
        * encoder_mask: Mask of shape BxT associated with padding tokens in the encoder input
        * initial_decoder_inputs: The very first input token to be decoder (only to be used in evaluation)
    '''
    # Extract tensors from batch
    encoder_ids_list = [item['encoder_ids'] for item in batch]
    encoder_mask_list = [item['encoder_mask'] for item in batch]
    
    # Pad encoder inputs
    encoder_ids = pad_sequence(encoder_ids_list, batch_first=True, padding_value=PAD_IDX)
    encoder_mask = pad_sequence(encoder_mask_list, batch_first=True, padding_value=0)
    
    # Initial decoder input for generation (pad token for each item in batch)
    initial_decoder_inputs = torch.full((len(batch), 1), PAD_IDX, dtype=torch.long)
    
    return encoder_ids, encoder_mask, initial_decoder_inputs

def get_dataloader(batch_size, split, use_augmentation=False):
    data_folder = 'data'
    dset = T5Dataset(data_folder, split, use_augmentation=use_augmentation)
    shuffle = split == "train"
    collate_fn = normal_collate_fn if split != "test" else test_collate_fn

    dataloader = DataLoader(dset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)
    return dataloader

def load_t5_data(batch_size, test_batch_size, use_augmentation=False):
    train_loader = get_dataloader(batch_size, "train", use_augmentation=use_augmentation)
    dev_loader = get_dataloader(test_batch_size, "dev", use_augmentation=False)
    test_loader = get_dataloader(test_batch_size, "test", use_augmentation=False)
    
    return train_loader, dev_loader, test_loader


def load_lines(path):
    with open(path, 'r') as f:
        lines = f.readlines()
        lines = [line.strip() for line in lines]
    return lines

def load_prompting_data(data_folder):
    # TODO
    return train_x, train_y, dev_x, dev_y, test_x